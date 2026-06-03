
import torch.nn as nn

#原来是高斯分布，现在改成了狄利克雷分布
class PolicyNet(nn.Module):
    def __init__(self, params):
        super(PolicyNet, self).__init__()
        
        def orthogonal_init(layer, gain=1.0):
            for name, param in layer.named_parameters():
                if 'bias' in name:
                    nn.init.constant_(param, 0)
                elif 'weight' in name:
                    nn.init.orthogonal_(param, gain=gain)
        
        self.fc1 = nn.Linear(params.obs_dim, params.p_hid_dims[0])
        self.fc2 = nn.Linear(params.p_hid_dims[0], params.p_hid_dims[1])
        self.fc3 = nn.Linear(params.p_hid_dims[1], params.action_dim)
        self.tanh = nn.Tanh()
        self.softplus = nn.Softplus()  # 用于确保浓度参数为正
         
        if params.use_orthogonal:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3, gain=0.01)
        
    def forward(self, obs):
        x = self.tanh(self.fc1(obs))
        x = self.tanh(self.fc2(x))
        
        # 输出Dirichlet分布的浓度参数
        concentration = self.softplus(self.fc3(x)) + 1e-8  # 确保正值，避免数值问题
        
        return concentration
    