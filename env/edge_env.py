import copy
import math
import numpy as np
from env.device_env import DeviceEnv



class MecEnv():
    def __init__(self, mec_id, params, node_manager=None):
        # 初始化代码保持不变（已移除日志记录）
        self.node_manager = node_manager
        self.delta = params.delta
        self.train_time_slots = params.train_time_slots
        self.eval_time_slots = params.eval_time_slots
        #任务
        self.task_num = params.task_num
        self.data_size_inl = params.data_size_inls[mec_id-1]
        self.comp_dens_inl = params.comp_dens_inls[mec_id-1]
       
        # 网络参数
        self.bandwidth = params.total_bandwidth / params.mec_num#带宽
        self.mec_channel_gain = None
        self.mec_noise_power = params.spec_dens * self.bandwidth#噪声功率
        
    
         #边缘节点
        self.address = params.Address[mec_id-1]#位置
        self.mec_path_loss = params.mec_path_loss[mec_id-1]#路径损失
        self.mec_trans_powers = params.mec_trans_powers[mec_id-1]#发射功率
        self.mec_num = params.mec_num
        self.mec_id = mec_id
        self.mec_comp_freq = params.mec_comp_freqs[mec_id-1]#工作频率
        self.mec_service_price = params.mec_service_price
        self.mec_engy_facs = params.mec_engy_facs[mec_id-1]
        
    
        self.comp_ql = 0
        self.current_comp_dly=None
        self.mec_sched_tasks = []
        self.device_num = params.device_num
        self.device_envs = []
        self.mec_sched_tasks = []
        self.temporary_storage = []

        
        for i in range(self.device_num):
            self.device_envs.append(DeviceEnv(i+1, params))
            task_msgs = self.device_envs[i].generate_task()
            self.temporary_storage.append(task_msgs)
        for sublist in self.temporary_storage:
            self.mec_sched_tasks.extend(sublist)


       
        self.local_comps = {}
        self.node_status = 'available'
        self.task_counter = 0
        self.re_performance = None
        
        
    def reset(self, node_performance):

        self.comp_ql = 0
        self.mec_channel_gain =  self.mec_path_loss * np.random.exponential(1)
        node_state, task_msgs = self.get_obs(node_performance)
        return node_state, task_msgs
    
        
    def get_obs(self, node_performance):
        # comp_ql = self.comp_ql
        # cgnp_rto = self.mec_channel_gain / self.mec_noise_power
        task_msgs = []
     
        #任务数据
        for i in range(len(self.mec_sched_tasks)):
            data_size = self.mec_sched_tasks[i].data_size
            comp_dens = self.mec_sched_tasks[i].comp_dens
            dly_cons = self.mec_sched_tasks[i].dly_cons
            taskms=[data_size, comp_dens, dly_cons]
            task_msgs.append(taskms)
           
        
        #节点数据
        node_state=[]
        
        # 提取所有节点的状态
        for node_id in range(1, self.mec_num + 1):#按顺序提取
                node_data = node_performance[node_id]
                node_state.append(node_data["task_queue_len"])
                node_state.append(node_data["comp"])
        node_state.append(0)#云端队列长度
        node_state.append(25)#云端计算能力
        #当前云端传输信噪比增益
        
        #提取网络状态
        network_state=[]
        for node_id in range(1, self.mec_num + 1):
            if node_id == self.mec_id:  # 本地节点
                node_data = node_performance[node_id]
                for key, val in node_data["cgnp_rto_mm"].items():
                    network_state.append(val)
                node_state.extend(network_state)
        return node_state, task_msgs  # node_state:17个值， task_msgs:3个列表，每个列表3个值

    def compute(self, act, status_monitor, node_manager):
       
        # 初始化各节点的卸载数据量字典
        offl_dzs_1 = {}
        offl_dzs_2 = {}
        offl_dzs_3 = {} 
        # offl_dzs_4 = {}
        # offl_dzs_5 = {}
        offl_dzs_cloud = {}
        
        # 计算每个节点的卸载数据量
        for i in range(self.device_num*self.task_num):
            task= self.mec_sched_tasks[i]
            task.scource_mec_id=self.mec_id
            # offloading ratio
            offl_dz_1=task.data_size * act[i][0]  #第一个节点卸载数据量
            offl_dzs_1[i] = offl_dz_1
            offl_dz_2=task.data_size * act[i][1]     #第二个节点卸载数据量
            offl_dzs_2[i] = offl_dz_2
            offl_dz_3=task.data_size * act[i][2]     #第三个节点卸载数据量
            offl_dzs_3[i] = offl_dz_3
            # offl_dz_4= task.data_size * act[i][3]     #第四个节点卸载数据量
            # offl_dzs_4[i] = offl_dz_4
            # offl_dz_5=task.data_size * act[i][4]     #第五个节点卸载数据量
            # offl_dzs_5[i] = offl_dz_5
            offl_dz_cloud=task.data_size * act[i][-1]  #云端卸载数据量
            offl_dzs_cloud[i] = offl_dz_cloud
            #task.offl_dz=[offl_dz_1, offl_dz_2, offl_dz_3, offl_dz_4, offl_dz_5, offl_dz_cloud]
            task.offl_dz=[offl_dz_1, offl_dz_2,offl_dz_3, offl_dz_cloud]
        offl_dzs_1 = sorted(offl_dzs_1.items(), key = lambda x: x[1])#排序
        offl_dzs_2 = sorted(offl_dzs_2.items(), key = lambda x: x[1])
        offl_dzs_3 = sorted(offl_dzs_3.items(), key = lambda x: x[1])
        # offl_dzs_4 = sorted(offl_dzs_4.items(), key = lambda x: x[1])
        # offl_dzs_5 = sorted(offl_dzs_5.items(), key = lambda x: x[1])
        offl_dzs_cloud = sorted(offl_dzs_cloud.items(), key = lambda x: x[1])
        #offl_dzs=[offl_dzs_1, offl_dzs_2, offl_dzs_3, offl_dzs_4, offl_dzs_5, offl_dzs_cloud]
        offl_dzs=[offl_dzs_1, offl_dzs_2,offl_dzs_3, offl_dzs_cloud]
        # 计算到各节点的传输速率
    
            # 传输功率比例
        trans_power = self.mec_trans_powers 
        
        # 修正遍历节点范围，避免 KeyError: 0
        node_data = node_manager[self.mec_id]
        cgnp_rto = node_data["cgnp_rto_mm"]
        trans_rate = {
            k: self.bandwidth * math.log(1 + trans_power * v, 2) * 1e-6
            for k, v in cgnp_rto.items()
        }
    
        # 修正：将 trans_rates 转为 numpy 数组后与 delta 相乘
        total_trans_dz = {
            k: self.delta *v
            for k, v in trans_rate.items()
        } # 传输的数据量
        total_offl_dz = {
            k: 0
            for k, v in trans_rate.items()
        }#卸载的数据量
            
        for id in range(1,len(offl_dzs)+1):
        #本地任务
          
     
            total_local_comp = self.comp_ql
            for task_id, offl_dz in offl_dzs[id-1]:
                sub_task = self.mec_sched_tasks[task_id]
                if id==self.mec_id:#本地计算offl_dzs_1
                    offl_dz = offl_dz* pow(10, 6) * \
                                    sub_task.comp_dens
                    total_local_comp += offl_dz 
                    sub_task.trans_time[id-1] = 0 #传输时间
                    sub_task.trans_engy[id-1] = 0 # 传输能耗
                    mec_comp_freq=self.mec_comp_freq
                
                    sub_task.comp_engy[id-1] = self.mec_engy_facs * offl_dz#计算能耗
            
                    sub_task.comp_dly[id-1] = total_local_comp /mec_comp_freq#计算延迟
                    sub_task.comp_expn[id-1] = total_local_comp * pow(10, 6) * sub_task.comp_dens * self.mec_service_price#计算费用
        
                elif id==len(offl_dzs):#第一个任务卸载到云端
                    offl_dz = min(offl_dz, total_trans_dz[id])
                    total_trans_dz[id] -= offl_dz
                    total_offl_dz[id] += offl_dz
                    if offl_dz ==0:
                        sub_task.trans_time[id-1] = 0
                        sub_task.trans_engy[id-1] =0
                        sub_task.comp_expn[id-1] =0 #计算费用
                        sub_task.comp_engy[id-1] =0 
                    else:
                        sub_task.trans_time[id-1] = total_offl_dz[id] / trans_rate[id]
                        sub_task.trans_engy[id-1] = trans_power * pow(10, -3) * \
                                            total_offl_dz[id]/ trans_rate[id]
                        sub_task.comp_engy[id-1] =0 #计算能耗
                        sub_task.comp_dly[id-1] = None#计算延迟
                        sub_task.comp_expn[id-1] =100 #计算费用
                else:#第一个任务卸载到第二个节点
                    offl_dz = min(offl_dz, total_trans_dz[id])
                    total_trans_dz[id] -= offl_dz
                    total_offl_dz[id] += offl_dz
                    if offl_dz ==0:
                        sub_task.trans_time[id-1] = 0
                        sub_task.trans_engy[id-1] =0
                    else:
                        sub_task.trans_time[id-1] = total_offl_dz[id] / trans_rate[id]
                        sub_task.trans_engy[id-1] = trans_power * pow(10, -3) * \
                                            total_offl_dz[id]/ trans_rate[id]
                    target_env = status_monitor.edge_nodes[id-1]  # 节点ID从1开始
                    target_env.sub_local_compute(id, sub_task,offl_dz,sub_task.trans_time[id-1])
                    
            
        
        # update computation-queue length
        self.comp_ql = max(0, total_local_comp - self.mec_comp_freq * self.delta)
        
        # update channel gain
        self.channel_gain = self.mec_path_loss * np.random.exponential(1)
    
        # 生成新任务
        mec_sched_tasks = copy.copy(self.mec_sched_tasks)
        self.temporary_storage.clear()

        for device_env in self.device_envs:
            task_msgs = device_env.generate_task()
            self.temporary_storage.append(task_msgs)

        self.mec_sched_tasks.clear()
        for sublist in self.temporary_storage:
            self.mec_sched_tasks.extend(sublist)

        return mec_sched_tasks
    


    def sub_local_compute(self, id, sub_task, offl_dz, trans_time):
        
        # 将卸载数据量转换为计算量（cycles）
        offl_dz_cycles = offl_dz * pow(10, 6) * sub_task.comp_dens
        
        # 如果这是该节点处理的第一个任务，从队列状态计算初始延迟
      
        self.current_comp_dly = self.comp_ql / self.mec_comp_freq
        
        # 更新计算队列：减去在delta时间内能处理的计算量
        self.comp_ql = max(0, self.comp_ql - self.mec_comp_freq * self.delta)
        
        # 计算任务的计算延迟
        # 开始时间 = max(当前累计延迟, 传输时间)
        # 执行时间 = 计算量 / 计算频率
        if trans_time == 0: # 没有传输时间
            sub_task.comp_dly[id-1]=0
        else:
            sub_task.comp_dly[id-1] = max(self.current_comp_dly, trans_time) + offl_dz_cycles / self.mec_comp_freq
        sub_task.comp_expn[id-1] = offl_dz_cycles * self.mec_service_price#计算费用
        sub_task.comp_engy[id-1] = self.mec_engy_facs * offl_dz_cycles#计算能耗
        # 更新计算队列长度
        # 计算在任务等待和执行期间能处理的计算量
        available_processing = self.mec_comp_freq * max(0, self.delta - max(self.current_comp_dly, trans_time))
        # 将剩余未处理的计算量加入队列
        self.comp_ql += max(0, offl_dz_cycles - available_processing)
                
        # 计算能耗
        sub_task.comp_engy[id-1] = self.mec_engy_facs * offl_dz_cycles
    
    
    
   