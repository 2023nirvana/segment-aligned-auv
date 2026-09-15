                                                                                          
import numpy as np
import math
import copy
from tidewave_usbl import TideWave, USBL
from scipy.optimize import minimize, differential_evolution
import matplotlib.pyplot as plt
import time


class Env(object):
    def __init__(self, args):
        # ---- paras args ----
        self.N_SNs = args.n_s
        self.N_AUV = args.N_AUV
        self.X_max = args.border_x
        self.Y_max = args.border_y
        self.border = np.array([self.X_max, self.Y_max])
        self.r_dc = args.R_dc
        self.N_POI = args.n_s
        self.epi_len = args.episode_length
        # ---- paras specified here ----
        self.USV_SHIFT_MAX = 4
        self.X_min = 0
        self.Y_min = 0
        self.r_dc = args.R_dc
        self.f = 20  # khz, AUV ~ SNs
        self.b = 1
        self.safe_dist = 10
        self.H = 100  # water depth
        self.V_max = 2.2
        self.V_min = 1.2
        self.S = 60
        self.P_u = 3e-2
        # ---- variables ----
        self.SoPcenter = np.zeros((self.N_POI, 2))  # center of SNs
        self.state_dim = 6 + 2 * (self.N_AUV - 1)
        self.state = [np.zeros(self.state_dim)] * self.N_AUV
        self.rewards = []
        self.xy = np.zeros((self.N_AUV, 2))
        self.obs_xy = np.zeros((self.N_AUV, 2))  # observation
        self.usv_xy = np.zeros(2)
        self.vxy = np.zeros((self.N_AUV, 2))
        self.dis = np.zeros((self.N_AUV, self.N_POI))
        self.dis_hor = np.zeros((self.N_AUV, self.N_POI))  # horizontal distance
        # ---- SNs ----
        self.LDA = [3, 5, 8, 12]  # poisson variables
        CoLDA = np.random.randint(0, len(self.LDA), self.N_POI)
        self.lda = [self.LDA[CoLDA[i]] for i in range(self.N_POI)]  # assign poisson
        self.b_S = np.random.randint(0.0, 1000.0, self.N_POI).astype(np.float32)
        self.Fully_buffer = 5000
        self.H_Data_overflow = [0] * self.N_AUV
        self.Q = np.array(
            [self.lda[i] * self.b_S[i] / self.Fully_buffer for i in range(self.N_POI)]
        )
        self.idx_target = np.argsort(self.Q)[-self.N_AUV :]
        self.updata = self.b_S[self.idx_target] / self.Fully_buffer
        # ---- Metrics ----
        self.FX = np.zeros(self.N_AUV)
        self.ec = np.zeros(self.N_AUV)
        self.TL = np.zeros(self.N_AUV)
        self.N_DO = 0
        self.crash = np.zeros(self.N_AUV)
        # ---- USBL ----
        self.usbl = USBL()
        # ---- TideWave ----
        self.tidewave = TideWave(self.H, self.X_max, self.Y_max, self.epi_len)
        self.tidewave.calc_tideWave()
        self.Ft = 0
        self.target_switched = [False] * self.N_AUV
        # ---- Ocean Current (vortex field) ----
        self.enable_current = getattr(args, 'enable_current', False)
        self.n_vortex = getattr(args, 'n_vortex', 3)
        self.current_max = getattr(args, 'current_max', 0.4)  # m/s
        self.vortex_centers = np.zeros((self.n_vortex, 2))
        self.vortex_Gamma = np.zeros(self.n_vortex)   # circulation
        self.vortex_delta = np.zeros(self.n_vortex)    # core radius
        self._init_vortex_field()

    def calcnegdetJ_USV(self, posit_usv):
        S_i = np.zeros(self.xy.shape[0])
        p_i = np.zeros(self.xy.shape[0])
        A_i = np.zeros(self.xy.shape[0])
        # get the tidewave height
        pos_usv_3d = np.zeros(3)
        pos_usv_3d[:2] = posit_usv
        pos_usv_3d[2] = self.tidewave.get_tideHeight(
            posit_usv[0] / self.X_max, posit_usv[1] / self.Y_max, self.Ft
        )
        # we don't consider coeffs
        for i in range(self.xy.shape[0]):
            pos_auv_3d = np.zeros(3)
            pos_auv_3d[:2] = self.xy[i]
            S_i[i] = np.linalg.norm(pos_usv_3d - pos_auv_3d)
            p_i[i] = np.linalg.norm(pos_auv_3d)
            A_i[i] = (p_i[i] ** 4 - 2 * (S_i[i] ** 2) * (p_i[i] ** 2)) / (
                2 * (S_i[i] ** 6)
            )
        det_J1 = np.sum(S_i ** (-2))
        det_J2 = np.sum(2 * A_i + S_i ** (-2))
        det_J3 = 0
        for i in range(self.xy.shape[0]):
            for j in range(i + 1, self.xy.shape[0]):
                vi = self.xy[i] - posit_usv
                vj = self.xy[j] - posit_usv
                sinij = np.linalg.norm(np.cross(vi, vj)) / (
                    np.linalg.norm(vi) * np.linalg.norm(vj)
                )
                det_J3 += 4 * A_i[i] * A_i[j] * (sinij) ** 2
        # if any value is not reasonable, return 0
        if np.sum(np.isnan(np.array([det_J1, det_J2, det_J3]))) != 0:
            return 0
        else:
            return -(det_J1 * det_J2 + det_J3)

    # bonus func: calculate optimal position for USV ()
    def calcposit_USV(self):
        init_guess = np.mean(self.xy, axis=0) if self.Ft == 0 else self.usv_xy
        bounds = (
            [
                (init_guess[0] - self.X_max, init_guess[0] + self.X_max),
                (init_guess[1] - self.Y_max, init_guess[1] + self.Y_max),
            ]
            if self.Ft == 0
            else [
                (
                    init_guess[0] - self.USV_SHIFT_MAX,
                    init_guess[0] + self.USV_SHIFT_MAX,
                ),
                (
                    init_guess[1] - self.USV_SHIFT_MAX,
                    init_guess[1] + self.USV_SHIFT_MAX,
                ),
            ]
        )
        tol = 1e-2 if self.Ft == 0 else 5e-2
        opt_asv_posit = differential_evolution(
            self.calcnegdetJ_USV, bounds=bounds, tol=tol, maxiter=500
        )  # DE performs well in finding global solution
        self.usv_xy = opt_asv_posit.x

        # data rate calculating

    def calcRate(self, f, b, d, dir=0):
        f1 = (f - b / 2) if dir == 0 else (f + b / 2)
        lgNt = 17 - 30 * math.log10(f1)
        lgNs = 40 + 26 * math.log10(f1) - 60 * math.log10(f + 0.03)
        lgNw = 50 + 20 * math.log10(f1) - 40 * math.log10(f + 0.4)
        lgNth = -15 + 20 * math.log10(f1)
        NL = 10 * math.log10(
            1000
            * b
            * (
                10 ** (lgNt / 10)
                + 10 ** (lgNs / 10)
                + 10 ** (lgNw / 10)
                + 10 ** (lgNth / 10)
            )
        )
        alpha = (
            0.11 * ((f1**2) / (1 + f1**2))
            + 44 * ((f1**2) / (4100 + f1**2))
            + (2.75e-4) * (f1**2)
            + 0.003
        )
        TL = 15 * math.log10(d) + alpha * (0.001 * d)
        SL = 10 * math.log10(self.P_u) + 170.77
        R = 0.001 * b * math.log(1 + 10 ** (SL - TL - NL), 2)
        return R

    def get_state(self):  # new func
        for i in range(self.N_AUV):
            state = []
            # we assume that the AUVs cannot communicate directly
            # therefore, we measure the positions of AUVs by the AUV-USV communication
            meas_posit = np.zeros(3)
            meas_posit[:2] = self.xy[i]
            usv_xyz = np.zeros(3)
            usv_xyz[:2] = self.usv_xy
            usv_xyz[2] = self.tidewave.get_tideHeight(
                usv_xyz[0] / self.X_max, usv_xyz[1] / self.Y_max, self.Ft
            )
            usv_auv_diff = usv_xyz - meas_posit  # symmetry
            usv_auv_diff = self.usbl.calcPosit(usv_auv_diff, idx=i)
            meas_posit = usv_xyz - usv_auv_diff
            # input
            self.obs_xy[i][:2] = meas_posit[:2]
        # then get locs
        for i in range(self.N_AUV):
            state = []
            for j in range(self.N_AUV):
                if j == i:
                    continue
                state.append(
                    (self.obs_xy[j] - self.obs_xy[i]).flatten()
                    / np.linalg.norm(self.border)
                )
            # posit Target SNs
            state.append(
                (self.target_Pcenter[i] - self.obs_xy[i]).flatten()
                / np.linalg.norm(self.border)
            )
            state.append((self.obs_xy[i]).flatten() / np.linalg.norm(self.border))
            # finally, FX and N_DO
            state.append([self.FX[i] / self.epi_len, self.N_DO / self.N_POI])
            self.state[i] = np.concatenate(tuple(state))

    # reset
    def _init_vortex_field(self):
        """随机初始化涡旋流场参数"""
        for k in range(self.n_vortex):
            self.vortex_centers[k] = [
                np.random.uniform(0.1 * self.X_max, 0.9 * self.X_max),
                np.random.uniform(0.1 * self.Y_max, 0.9 * self.Y_max),
            ]
            self.vortex_Gamma[k] = np.random.uniform(30, 80) * np.random.choice([-1, 1])
            self.vortex_delta[k] = np.random.uniform(20, 60)

    def get_current_velocity(self, pos, t=0):
        """Lamb-Oseen 涡旋场叠加: v_θ = Γ/(2πr)·(1-exp(-r²/δ²))"""
        if not self.enable_current:
            return np.zeros(2)
        vx, vy = 0.0, 0.0
        for k in range(self.n_vortex):
            dx = pos[0] - self.vortex_centers[k, 0]
            dy = pos[1] - self.vortex_centers[k, 1]
            r_sq = dx**2 + dy**2 + 1e-6
            r = np.sqrt(r_sq)
            delta_sq = self.vortex_delta[k] ** 2
            v_theta = (self.vortex_Gamma[k] / (2 * np.pi * r)) * (
                1 - np.exp(-r_sq / delta_sq)
            )
            # tangential → (vx, vy): perpendicular to radial
            vx += -v_theta * dy / r
            vy += v_theta * dx / r
        # clamp magnitude
        speed = np.sqrt(vx**2 + vy**2)
        if speed > self.current_max:
            vx *= self.current_max / speed
            vy *= self.current_max / speed
        return np.array([vx, vy])

    def reset(self):
        self.FX = np.zeros(self.N_AUV)
        self.ec = np.zeros(self.N_AUV)
        self.TL = np.zeros(self.N_AUV)
        self.N_DO = 0
        self.crash = np.zeros(self.N_AUV)
        # assign x/y to SNs
        self.SoPcenter[:, 0] = np.random.randint(
            self.safe_dist, self.X_max - self.safe_dist, size=self.N_POI
        )
        self.SoPcenter[:, 1] = np.random.randint(
            self.safe_dist, self.Y_max - self.safe_dist, size=self.N_POI
        )
        # assign x/y to AUVs, the distance between AUVs > 2 * safe_dist
        while True:
            dist_ok = True
            self.xy[0] = np.random.randint(
                self.safe_dist, self.X_max - self.safe_dist, size=self.N_AUV
            )
            self.xy[1] = np.random.randint(
                self.safe_dist, self.Y_max - self.safe_dist, size=self.N_AUV
            )
            for i in range(self.N_AUV):
                for j in range(i + 1, self.N_AUV):
                    if np.linalg.norm(self.xy[i] - self.xy[j]) < 2 * self.safe_dist:
                        dist_ok = False
            if dist_ok == True:
                break
        # 每episode重新生成涡旋场
        if self.enable_current:
            self._init_vortex_field()
        # reset the position of ASV
        self.calcposit_USV()
        self.b_S = np.random.randint(0, 1000, self.N_POI)
        # assign target SNs
        self.Q = np.array(
            [self.lda[i] * self.b_S[i] / self.Fully_buffer for i in range(self.N_POI)]
        )
        self.idx_target = np.argsort(self.Q)[-self.N_AUV :]
        self.updata = self.b_S[self.idx_target] / self.Fully_buffer
        self.target_Pcenter = self.SoPcenter[self.idx_target]
        self.target_switched = [False] * self.N_AUV

        # states
        self.get_state()
        return self.state

    def posit_change(self, actions, hovers):
        for i in range(self.N_AUV):
            # action mapping
            actions[i][0] = 0.5 * (actions[i][0] + 1)
            detX = (actions[i][0] * (self.V_max - self.V_min) + self.V_min) * math.cos(
                actions[i][1] * math.pi
            )
            detY = (actions[i][0] * (self.V_max - self.V_min) + self.V_min) * math.sin(
                actions[i][1] * math.pi
            )
            self.vxy[i, 0] = detX
            self.vxy[i, 1] = detY
            V = math.sqrt(pow(detX, 2) + pow(detY, 2))
            if hovers[i] == True:
                detX = 0
                detY = 0
            xy_ = copy.deepcopy(self.xy[i])
            xy_[0] += detX
            xy_[1] += detY
            # 施加洋流扰动
            if self.enable_current:
                v_current = self.get_current_velocity(xy_, self.Ft)
                xy_[0] += v_current[0]
                xy_[1] += v_current[1]
            # getting the metric of crossing the border
            Flag = False
            self.FX[i] = (
                np.sum((xy_ - np.array([0, 0])) < 0) + np.sum((self.border - xy_) < 0)
            ) > 0
            Flag = (np.sum((xy_) < 0) + np.sum((self.border - xy_) < 0)) == 0
            if not Flag:  # Flag False -> cross the border
                xy_[0] -= detX
                xy_[1] -= detY
            if Flag and (hovers[i] == False):
                F = (0.7 * self.S * (V**2)) / 2
                self.ec[i] = (F * V) / (
                    -0.081 * (V**3) + 0.215 * (V**2) - 0.01 * V + 0.541
                ) + 15
            else:
                self.ec[i] = 90 + 15
            # assigning positions
            self.xy[i] = xy_
        self.calcposit_USV()

    def step_move(self, hovers):
        self.N_DO = 0
        self.b_S += [np.random.poisson(self.lda[i]) for i in range(self.N_POI)]
        for i in range(self.N_POI):  # check data overflow
            if self.b_S[i] >= self.Fully_buffer:
                self.N_DO += 1
                self.b_S[i] = self.Fully_buffer
        self.updata = self.b_S[self.idx_target] / self.Fully_buffer
        self.crash = np.zeros(self.N_AUV)
        self.TL = np.zeros(self.N_AUV)
        self.rewards = np.zeros(self.N_AUV)
        data_rate = np.zeros(self.N_AUV)
        # get state
        self.get_state()
        # get crash information
        for i in range(self.N_AUV):
            for j in range(self.N_AUV):
                if j == i:
                    continue
                dxy = (self.xy[j] - self.xy[i]).flatten()
                sd = np.linalg.norm(dxy)
                if sd < 5:
                    self.crash[i] += 1
            # then calculating dis AUV ~ target SNs
            self.calc_dist(i)
            if self.dis_hor[i, self.idx_target[i]] < self.r_dc:
                self.TL[i] = True
                data_rate[i] = max(
                    self.calcRate(self.f, self.b, self.dis[i, self.idx_target[i]], 0),
                    self.calcRate(self.f, self.b, self.dis[i, self.idx_target[i]], 1),
                )
                self.b_S[self.idx_target[i]] = 0
            self.rewards = self.compute_reward()
        return self.state, self.rewards, self.TL, data_rate, self.ec, self.crash

    def calc_dist(self, idx):
        # get height
        H = self.tidewave.get_tideHeight(
            self.xy[idx][0] / self.X_max, self.xy[idx][1] / self.Y_max, self.Ft
        )
        for i in range(self.N_POI):
            self.dis[idx][i] = math.sqrt(
                pow(self.SoPcenter[i][0] - self.xy[idx][0], 2)
                + pow(self.SoPcenter[i][1] - self.xy[idx][1], 2)
                + pow(self.H, 2)
            )
            self.dis_hor[idx][i] = math.sqrt(
                pow(self.SoPcenter[i][0] - self.xy[idx][0], 2)
                + pow(self.SoPcenter[i][1] - self.xy[idx][1], 2)
            )

    def CHOOSE_AIM(self, idx=0, lamda=0.05):
        old_target_idx = self.idx_target[idx]
        self.calc_dist(idx=idx)
        Q = np.array(
            [
                self.lda[i] * self.b_S[i] / self.Fully_buffer - lamda * self.dis[idx][i]
                for i in range(self.N_POI)
            ]
        )
        idx_target = np.argsort(Q)[-self.N_AUV :]
        inter = np.intersect1d(idx_target, self.idx_target)
        if len(inter) < len(self.idx_target):
            diff = np.setdiff1d(idx_target, inter)
            self.idx_target[idx] = diff[0]
        else:
            idx_target = np.argsort(self.Q)[-(self.N_AUV + 1) :]
            self.idx_target[idx] = idx_target[0]
        self.target_Pcenter = self.SoPcenter[self.idx_target]
        self.target_switched[idx] = (self.idx_target[idx] != old_target_idx)
        # state[i]
        st_idx = 2 * (self.N_AUV - 1)
        self.state[idx][st_idx : st_idx + 2] = (
            self.target_Pcenter[idx] - self.xy[idx]
        ).flatten() / np.linalg.norm(self.border)
        self.state[idx][-1] = self.N_DO / self.N_POI
        return self.state[idx]

    def compute_reward(self):
        """
        统一奖励函数 - 所有算法使用相同奖励
        
        设计原则：
        1. 简洁：只保留核心奖励项，避免过多超参数
        2. 平滑：碰撞惩罚使用平滑函数，提供更好的梯度
        3. 体现稳定性：平滑的避碰奖励天然鼓励稳定控制
        
        奖励构成：
        - 距离惩罚：靠近目标
        - 安全惩罚：平滑的避碰函数（d_safe=15, d_crit=8）
        - 采集奖励：完成数据采集
        - 能耗惩罚：高效移动
        """
        reward = np.zeros(self.N_AUV)
        
        # 安全距离参数
        d_safe = 15.0   # 开始产生梯度的距离
        d_crit = 8.0    # 危险距离
        
        for i in range(self.N_AUV):
            # === 1. 目标跟踪 ===
            dist_to_target = np.linalg.norm(self.xy[i] - self.target_Pcenter[i])
            reward[i] -= 0.5 * dist_to_target
            
            # === 2. 安全避碰 (平滑惩罚) ===
            # 使用平滑函数：在d_safe附近就开始有梯度，而不是硬阈值
            for j in range(self.N_AUV):
                if i != j:
                    d_ij = np.linalg.norm(self.xy[j] - self.xy[i])
                    
                    if d_ij < d_safe:
                        # 平滑惩罚：(d_safe - d) / (d_safe - d_crit) 归一化到[0,1]
                        # 在d=d_safe时惩罚=0，在d=d_crit时惩罚最大
                        if d_ij > d_crit:
                            # 在[d_crit, d_safe]区间：平滑过渡
                            penalty = (d_safe - d_ij) / (d_safe - d_crit)
                            reward[i] -= 3.0 * penalty  # 温和惩罚
                        else:
                            # d < d_crit：危险区域，强惩罚
                            reward[i] -= 3.0 + 8.0 * (d_crit - d_ij) / d_crit
            
            # === 3. 边界惩罚 ===
            if self.FX[i] > 0:
                reward[i] -= 5.0  # 增大越界惩罚
            
            # === 4. 数据采集奖励 ===
            if self.TL[i] > 0:
                reward[i] += 15.0
            
            # === 5. 能耗效率 ===
            reward[i] -= 0.08 * self.ec[i]
            
            # === 6. 数据溢出惩罚 (全局) ===
            reward[i] -= 0.1 * self.N_DO
        
        return reward

    # ======== Phase 2/3 Extensions ========
    
    def compute_data_urgency(self, device_idx, alpha=0.6):
        """
        计算数据上传紧迫度 (DUU) - Phase 3
        U = α·(Q/Q_max) + (1-α)·(W/W_max)
        """
        Q = self.b_S[device_idx]
        urgency = alpha * (Q / self.Fully_buffer)
        return urgency
    
    def compute_overflow_time(self, device_idx):
        """
        计算设备溢出预测时间 - Phase 3
        T_overflow = (Q_max - Q) / λ
        """
        Q = self.b_S[device_idx]
        lam = self.lda[device_idx] + 1e-6
        T_overflow = (self.Fully_buffer - Q) / lam
        return T_overflow
    
    def get_turb_at_position(self, pos):
        """获取指定位置的湍流速度 - Phase 2"""
        if not self.enable_current:
            return np.zeros(2)
        return self.get_current_velocity(pos, self.Ft)
    
    def get_turb_magnitude(self):
        """获取所有AUV位置的湍流强度 - Phase 2"""
        mags = []
        for i in range(self.N_AUV):
            v_turb = self.get_turb_at_position(self.xy[i])
            mags.append(np.linalg.norm(v_turb))
        return np.array(mags)
    
    def get_vortex_params(self):
        """获取涡旋参数用于EALF - Phase 2"""
        if not self.enable_current:
            return None
        params = np.zeros((self.n_vortex, 4))
        for k in range(self.n_vortex):
            params[k, 0] = self.vortex_centers[k, 0]
            params[k, 1] = self.vortex_centers[k, 1]
            params[k, 2] = self.vortex_Gamma[k]
            params[k, 3] = self.vortex_delta[k]
        return params
    
    def get_inter_auv_distances(self):
        """获取AUV间距离矩阵 - Phase 3"""
        dists = np.zeros((self.N_AUV, self.N_AUV))
        for i in range(self.N_AUV):
            for j in range(self.N_AUV):
                if i != j:
                    dists[i, j] = np.linalg.norm(self.xy[i] - self.xy[j])
        return dists
    
    def get_tracking_errors(self):
        """获取所有AUV的跟踪误差 - Phase 2 PPC"""
        errors = np.zeros(self.N_AUV)
        for i in range(self.N_AUV):
            errors[i] = np.linalg.norm(self.xy[i] - self.target_Pcenter[i])
        return errors
    
    def get_device_states(self):
        """获取所有设备状态 - Phase 3"""
        return {
            'buffers': self.b_S.copy(),
            'rates': np.array(self.lda),
            'urgencies': np.array([self.compute_data_urgency(i) for i in range(self.N_POI)]),
            'overflow_times': np.array([self.compute_overflow_time(i) for i in range(self.N_POI)]),
            'overflow_count': self.N_DO,
        }
    
    def get_extended_state(self, agent_idx):
        """
        获取增广状态 (用于Phase 2/3)
        包含: 基础状态 + 湍流信息 + 通信信息 + 任务信息
        """
        base_state = self.state[agent_idx].copy()
        
        # 湍流信息
        turb_mag = np.linalg.norm(self.get_turb_at_position(self.xy[agent_idx]))
        
        # 最近邻距离
        min_neighbor_dist = float('inf')
        for j in range(self.N_AUV):
            if j != agent_idx:
                d = np.linalg.norm(self.xy[agent_idx] - self.xy[j])
                min_neighbor_dist = min(min_neighbor_dist, d)
        min_neighbor_dist = min_neighbor_dist / np.linalg.norm(self.border)
        
        # 目标设备紧迫度
        target_urgency = self.compute_data_urgency(self.idx_target[agent_idx])
        
        # 跟踪误差
        tracking_error = np.linalg.norm(self.xy[agent_idx] - self.target_Pcenter[agent_idx])
        tracking_error_norm = tracking_error / np.linalg.norm(self.border)
        
        # 组合增广状态
        extended = np.concatenate([
            base_state,
            [turb_mag / self.current_max if self.enable_current else 0.0],
            [min_neighbor_dist],
            [target_urgency],
            [tracking_error_norm],
        ])
        
        return extended
