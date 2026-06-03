from torch.distributions import Dirichlet  # 从 PyTorch 导入狄利克雷分布，用于采样概率向量
import numpy as np  # 导入 numpy 库并简写为 np，常用于数值计算和数组操作
import torch  # 导入 PyTorch 库，用于深度学习模型和张量运算
from torch.distributions import Normal  # 从 PyTorch 导入正态分布（在本文件中未使用，但可能用于其他目的）
from network.policy_net import PolicyNet  # 从 project 的 network 模块导入策略网络类 PolicyNet
from util.utils import GetPolicyInputs  # 从 util.utils 导入数据预处理函数 GetPolicyInputs
import numpy as np  # 重复导入 numpy（可以保留，不影响功能，但通常不需要重复导入）

class MecAgent():  # 定义一个名为 MecAgent 的智能体类
    def __init__(self, agent_id, params):  # 初始化方法，接收 agent_id 和 参数对象 params
        # agent id
        self.agent_id = agent_id  # 保存智能体的 id，便于区分不同智能体
        self.device_num = params.device_num  # 新增设备数量参数
        self.task_num = params.task_num  # 新增任务数量参数
        
        # policy network
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 根据是否有 GPU 来选择计算设备（cuda 或 cpu）
        self.p_net = PolicyNet(params).to(self.device)  # 创建策略网络并移动到指定设备上
        self.action_dim = params.action_dim  # 保存动作维度，表示动作向量的长度
        # evaluation mode
        self.eval_mode = params.eval_mode  # 保存评估模式字符串，用于控制评估时的行为
      

    def choose_action(self, obs, evaluate):  # 选择动作的方法：输入观测 obs，evaluate 表示是否处于评估模式
        if not evaluate or (evaluate and self.eval_mode == "mappo"):  # 如果是训练模式，或评估且模式为 mappo，则进入此分支
            with torch.no_grad():  # 在这里不需要计算梯度，禁用梯度追踪可以节省内存和计算
                p_inputs = GetPolicyInputs(obs)  # 调用预处理函数把原始观测转为策略网络需要的输入格式
                concentration = self.p_net(p_inputs)  # 使用策略网络获得狄利克雷分布的浓度参数（正数向量）
                
            if evaluate:  # 如果是评估模式（evaluate=True）
                # 评估模式下使用期望比例（分布的均值）作为动作
                expected_proportions = concentration / torch.sum(concentration, dim=-1, keepdim=True)  # 把浓度参数归一化为比例（期望值）
                act = (expected_proportions * 10).squeeze(dim=0).tolist()  # 将比例放大到 [0,10] 范围，移除第 0 维并转换为 Python 列表
                act_logprob = None  # 评估模式下不返回动作的对数概率
            else:
                # 训练模式下从狄利克雷分布采样
                distribution = Dirichlet(concentration)  # 使用浓度参数创建狄利克雷分布对象
                sampled_proportions = distribution.rsample()  # 使用重参数化方法采样（便于后续求梯度）
                if self.device_num*self.task_num==1:
                    act = [(sampled_proportions).squeeze(dim=0).tolist()]
                else:
                    act = (sampled_proportions).squeeze(dim=0).tolist()  # 把采样到的比例转换为列表，范围通常在 [0,1]
                log_prob = distribution.log_prob(sampled_proportions)  # 计算采样动作的对数概率（用于优化）
                act_logprob = log_prob.tolist()  # 把对数概率转换为 Python 列表
                
        elif self.eval_mode == "local_comp":  # 如果评估模式为 local_comp（本地计算）
            act = [0 for i in range(self.action_dim)]  # 返回一个全 0 的动作向量，表示完全本地执行
            act_logprob = None  # 不返回对数概率
        elif self.eval_mode == "edge_comp":  # 如果评估模式为 edge_comp（边缘计算）
            act = [10 for i in range(self.action_dim)]  # 返回一个全 10 的动作向量，表示完全边缘执行
            act_logprob = None  # 不返回对数概率
        else:
            # 随机生成满足狄利克雷分布特性的随机动作（作为兜底方案）
            random_dirichlet = Dirichlet(torch.ones(self.action_dim))  # 创建均匀狄利克雷分布（参数全 1）
            random_proportions = random_dirichlet.sample()  # 从该分布采样一个随机比例向量
            act = (random_proportions * 10).tolist()  # 将比例放大到 [0,10] 并转换为列表
            act_logprob = None  # 不返回对数概率
            
        return act, act_logprob  # 返回动作和动作的对数概率（如果有的话）
    def load_net(self, path):  # 从磁盘加载策略网络参数
        self.p_net.load_state_dict(torch.load(path))  # 加载状态字典并更新 p_net 的权重
    
    def update_net(self, params):  # 使用传入的参数直接更新策略网络（通常 params 是 state_dict）
        self.p_net.load_state_dict(params)  # 加载新的参数到策略网络



