from env.edge_env import MecEnv
from env.cld_env import CldEnv
from network.node_manager import NodeStatusMonitor


class CloudEnv():
    def __init__(self, params):
        """
        初始化云环境类
        
        参数:
            params: 包含环境配置参数的对象
        """
        self.task_num = params.task_num
        self.device_num = params.device_num
        self.mec_num = params.mec_num  # MEC(多接入边缘计算)节点的数量
       

        # cld env
        self.cld_env = CldEnv(params)
        # mec envs
        self.mec_envs =[]

        #初始化MEC环境
        for i in range(self.mec_num):
            self.mec_envs.append(MecEnv(i+1, params))

        # 初始化节点管理器并添加MEC节点
        self.node_manager=NodeStatusMonitor()  # 创建NodeManager实例
        for mec_env in self.mec_envs:
            self.node_manager.add_node(mec_env)  # 将每个MEC节点添加到管理器
        # reward
        self.cld_expense_weights = params.cld_expense_weights
        self.cld_energy_weights = params.cld_energy_weights

        
    def reset(self):
        try:
           
            mec_obss = [None for i in range(self.mec_num)]
            node_performance = self.node_manager.get_node_status()
            for i in range(self.mec_num):
                mec_obss[i]= self.mec_envs[i].reset(node_performance)
            return mec_obss
        except Exception:
            raise



    """ def step(self, mec_acts):
        logger.info("CloudEnv.step() called, mec_acts: %s", mec_acts)
        try:
            node_performance = self.node_manager.get_node_status()
            mec_sched_tasks = [None for i in range(self.mec_num)]
            
            # 执行MEC节点的计算
            for i in range(self.mec_num):
                logger.debug(f"step: 计算第{i}个MEC节点卸载任务")
                sched_tasks = self.mec_envs[i].compute(mec_acts[i], self.node_manager, node_performance)
                mec_sched_tasks[i] = sched_tasks

            #self.cld_env.compute(mec_sched_tasks)

            # 初始化变量
            mec_rewards = [0 for i in range(self.mec_num)]
            mec_costs = [0 for i in range(self.mec_num)]
            mec_comp_dlys = [0 for i in range(self.mec_num)]
            mec_csum_engys = [0 for i in range(self.mec_num)]
            mec_comp_expns = [0 for i in range(self.mec_num)]
            mec_overtime_nums = [0 for i in range(self.mec_num)]
            
            # 计算全局指标
            total_tasks = 0
            total_overtime = 0
            mec_loads = []  # 各MEC负载
            mec_task_counts = []  # 各MEC任务数量
            jiont_reward=[0 for i in range(self.mec_num)]
            
            # 第一遍遍历：计算个人奖励和收集统计信息
            for i in range(self.mec_num):
                sched_tasks = mec_sched_tasks[i]
                task_num = len(sched_tasks)
                total_tasks += task_num
                mec_task_counts.append(task_num)
                
                # 计算MEC负载（基于任务数量和处理能力）
                mec_load = task_num / max(0.0001, self.mec_envs[i].comp_ql)
                mec_loads.append(mec_load)
                
                for j in range(task_num):#每个任务奖励
                    
                    
                    task = sched_tasks[j]
                    comp_dly = max(task.e_comp_dly)
                    mec_comp_dlys[i] += 1 / (j + 1) * (comp_dly - mec_comp_dlys[i])
                    #csum_engy = sum(task.trans_time_engy)
                    csum_engy = sum(task.trans_time_engy) + sum(task.el_csum_engy)
                
                    mec_csum_engys[i] += 1 / (j + 1) * (csum_engy - mec_csum_engys[i])
                    total_expn = sum(task.comp_expn)
                    mec_comp_expns[i] += 1 / (j + 1) * (total_expn - mec_comp_expns[i])
                    
                    if comp_dly > task.dly_cons:
                        mec_rewards[i] += -1000  # 降低单次超时惩罚
                        mec_overtime_nums[i] += 1
                        total_overtime += 1
                    else:
                        norm_csum_engy = task.norm_csum_engy
                        norm_comp_expn = task.norm_comp_expn
                        individual_reward = -100 * (self.cld_energy_weights[i] * 
                                                csum_engy / norm_csum_engy +
                                                self.cld_expense_weights[i] * 
                                                total_expn / norm_comp_expn)
                        mec_rewards[i] += individual_reward

            # 计算协作相关指标
            # 负载均衡奖励
            avg_load = sum(mec_loads) / self.mec_num if self.mec_num > 0 else 0
            load_imbalance = 0
            if total_tasks > 0:
                load_imbalance = sum([abs(load - avg_load) for load in mec_loads]) / self.mec_num
            load_balance_reward = -500 * load_imbalance  # 负载越均衡，奖励越高

            # 全局效率奖励
            overtime_ratio = total_overtime / total_tasks if total_tasks > 0 else 0
            global_efficiency_reward = -2000 * overtime_ratio  # 全局超时率惩罚

            # 任务完成率奖励
            completion_rate = (total_tasks - total_overtime) / total_tasks if total_tasks > 0 else 1
            completion_reward = 1000 * completion_rate  # 任务完成率越高，奖励越高

            # 计算联合奖励（用于全局Critic）
            joint_reward = (sum(mec_rewards) + 
                        load_balance_reward + 
                        global_efficiency_reward + 
                        completion_reward)

            # 为每个智能体重新分配奖励（包含协作成分）
            normalized_mec_rewards = [0 for i in range(self.mec_num)]
            for i in range(self.mec_num):
                # 归一化个人奖励（避免任务数量差异导致的偏差）
                personal_norm = mec_rewards[i] / max(1, mec_task_counts[i]) if mec_task_counts[i] > 0 else 0
                
                # 负载均衡贡献（该MEC负载与平均负载的接近程度）
                load_balance_contribution = 1 - (abs(mec_loads[i] - avg_load) / (avg_load + 1e-6)) if avg_load > 0 else 1
                load_contribution = 0.3 * load_balance_reward * load_balance_contribution
                
                # 全局效率贡献（基于该MEC的超时率）
                mec_overtime_ratio = mec_overtime_nums[i] / max(1, mec_task_counts[i])
                efficiency_contribution = 0.3 * global_efficiency_reward * (1 - mec_overtime_ratio)
                
                # 任务完成贡献
                mec_completion_rate = (mec_task_counts[i] - mec_overtime_nums[i]) / max(1, mec_task_counts[i])
                completion_contribution = 0.2 * completion_reward * mec_completion_rate
                
                # 组合最终奖励
                normalized_mec_rewards[i] = (
                    0.4 * personal_norm + 
                    load_contribution + 
                    efficiency_contribution + 
                    completion_contribution
                )
                
                # 记录调试信息
                logger.debug(f"MEC {i} 奖励分解: "
                            f"个人={0.4 * personal_norm:.2f}, "
                            f"负载={load_contribution:.2f}, "
                            f"效率={efficiency_contribution:.2f}, "
                            f"完成={completion_contribution:.2f}, "
                            f"总奖励={normalized_mec_rewards[i]:.2f}")

            joint_cost = sum(mec_costs)
            next_mec_obss = [None for i in range(self.mec_num)]
            node_performance = self.node_manager.get_node_status()
            for i in range(self.mec_num):
                next_mec_obss[i] = self.mec_envs[i].get_obs(node_performance)
            
            return joint_reward, normalized_mec_rewards, \
                joint_cost, mec_costs, \
                mec_comp_dlys, mec_csum_engys, \
                mec_comp_expns, mec_overtime_nums, \
                next_mec_obss
                
        except Exception as e:
            logger.error("step 发生异常: %s", e, exc_info=True)
            raise
         """
        
    def step(self, mec_acts):
        node_performance = self.node_manager.get_node_status()
        mec_sched_tasks = [None for i in range(self.mec_num)]
        for i in range(self.mec_num):
            sched_tasks = self.mec_envs[i].compute(mec_acts[i], self.node_manager, node_performance)
            mec_sched_tasks[i] = sched_tasks

        mec_rewards = [0 for i in range(self.mec_num)]
        mec_costs = [0 for i in range(self.mec_num)]
        mec_comp_dlys = [0 for i in range(self.mec_num)]
        mec_csum_engys = [0 for i in range(self.mec_num)]
        mec_comp_expns = [0 for i in range(self.mec_num)]
        mec_overtime_nums = [0 for i in range(self.mec_num)]

        for i in range(self.mec_num):
            sched_tasks = mec_sched_tasks[i]
            task_num = len(sched_tasks)
            for j in range(task_num):
                task = sched_tasks[j]
                #comp_dly = max(task.e_comp_dly)+ task.transtime_le
                #mec_comp_dlys[i] += 1 / (j + 1) * (comp_dly - mec_comp_dlys[i])
                #时间(本地到边缘传输时间+边缘本地计算时间+边缘之间传输时间)
                comp_dly = task.transtime_le+sum(task.e_comp_dly)+sum(task.trans_time) 
                mec_comp_dlys[i] += 1 / (j + 1) * (comp_dly - mec_comp_dlys[i])
                #能耗（本地到边缘传输能耗+边缘本地计算能耗+边缘之间传输能耗）
                csum_engy = task.le_csum_engy+ sum(task.e_comp_engy) +sum(task.trans_time_engy) 
                mec_csum_engys[i] += 1 / (j + 1) * (csum_engy - mec_csum_engys[i])
                #费用
                total_expn = sum(task.comp_expn)
                mec_comp_expns[i] += 1 / (j + 1) * (total_expn - mec_comp_expns[i])
                mec_costs[i] += self.cld_energy_weights[i] * csum_engy + \
                                self.cld_expense_weights[i] * total_expn
                if comp_dly > task.dly_cons:
                    mec_overtime_nums[i] += 1
                    mec_rewards[i] += -5000
                else:
                    norm_csum_engy = task.norm_csum_engy
                    norm_comp_expn = task.norm_comp_expn
                    # mec_rewards[i] += -10 * (self.cld_energy_weights[i] *
                    #                         csum_engy / norm_csum_engy +
                    #                         self.cld_expense_weights[i] *
                    #                         total_expn / norm_comp_expn)
                    #self.cld_energy_weights=0.8, self.cld_expense_weights=0.2
                    mec_rewards[i] += -1000 * (0.5 *
                                            csum_engy / norm_csum_engy +
                                            0.5 * comp_dly / task.dly_cons)
        joint_reward = sum(mec_rewards)
        joint_cost= sum(mec_costs)

        next_mec_obss = [None for i in range(self.mec_num)]
        node_performance = self.node_manager.get_node_status()
        for i in range(self.mec_num):
            next_mec_obss[i] = self.mec_envs[i].get_obs(node_performance)

        return joint_reward, mec_rewards, \
            joint_cost, mec_costs, \
            mec_comp_dlys, mec_csum_engys, \
            mec_comp_expns, mec_overtime_nums, \
            next_mec_obss
