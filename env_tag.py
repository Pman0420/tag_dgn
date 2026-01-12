import torch

class VecTagEnv:
    """
    並列（num_envs 個）の鬼ごっこ環境を GPU Tensor で計算する。

    ここでやっていること（重要）:
    - 観測を 3次元 -> 5次元へ拡張:
        obs = [x_norm, y_norm, dist_norm, dx_norm, dy_norm]
      dx,dy を入れることで「逃げがどっち方向にいるか」を表現できる
    - 鬼の盤外行動に invalid_penalty を与える:
      端で不合法行動を繰り返して停止する学習を抑制する
    - 距離シェーピング: 近づいたら＋、離れたら－
    """

    def __init__(self,
                 num_envs=256,
                 size=10,
                 max_steps=200,
                 device="cuda",
                 step_penalty=-0.01,
                 catch_reward=1.0,
                 invalid_penalty=-0.2,
                 dist_shaping=0.01):
        self.num_envs = int(num_envs)
        self.size = int(size)
        self.max_steps = int(max_steps)
        self.device = device

        self.step_penalty = float(step_penalty)
        self.catch_reward = float(catch_reward)
        self.invalid_penalty = float(invalid_penalty)
        self.dist_shaping = float(dist_shaping)

        # 位置: (N,2) int64 [x,y]
        self.chaser = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.device)
        self.runner = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.device)
        self.steps  = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)

        # 固定テンソル（毎回作らない）
        self._catch_reward_t = torch.tensor(self.catch_reward, dtype=torch.float32, device=self.device)

    def reset(self, mask=None):
        """
        maskがNone: 全環境をリセット
        maskがBoolTensor: Trueの環境だけリセット
        """
        if mask is None:
            mask = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)

        m = int(mask.sum().item())
        if m == 0:
            return self.obs_chaser()

        # ランダム初期化（同じマスに置かれる可能性はあるが、まずはOK）
        self.chaser[mask, 0] = torch.randint(0, self.size, (m,), device=self.device)
        self.chaser[mask, 1] = torch.randint(0, self.size, (m,), device=self.device)
        self.runner[mask, 0] = torch.randint(0, self.size, (m,), device=self.device)
        self.runner[mask, 1] = torch.randint(0, self.size, (m,), device=self.device)

        self.steps[mask] = 0
        return self.obs_chaser()

    def manhattan(self):
        """マンハッタン距離 (N,)"""
        return (self.chaser - self.runner).abs().sum(dim=1)

    def obs_chaser(self):
        """
        鬼の観測 (N,5):
        [x_norm, y_norm, dist_norm, dx_norm, dy_norm]
        """
        denom = float(self.size - 1)

        x = self.chaser[:, 0].float() / denom
        y = self.chaser[:, 1].float() / denom

        dist = self.manhattan().float()                    # 0 .. 2*(size-1)
        dist_norm = dist / (2.0 * denom)

        dx = (self.runner[:, 0] - self.chaser[:, 0]).float() / denom   # -1 .. +1
        dy = (self.runner[:, 1] - self.chaser[:, 1]).float() / denom   # -1 .. +1

        return torch.stack([x, y, dist_norm, dx, dy], dim=1)

    def _apply_action(self, pos, action):
        """
        pos: (N,2) long
        action: (N,) long [0..4]
          0=up(x-1), 1=down(x+1), 2=left(y-1), 3=right(y+1), 4=stay
        return:
          new_pos: (N,2) long
          invalid: (N,) bool  (盤外に出ようとした)
        """
        new_pos = pos.clone()

        x = new_pos[:, 0]
        y = new_pos[:, 1]

        cand_x = x.clone()
        cand_y = y.clone()

        cand_x = torch.where(action == 0, cand_x - 1, cand_x)
        cand_x = torch.where(action == 1, cand_x + 1, cand_x)
        cand_y = torch.where(action == 2, cand_y - 1, cand_y)
        cand_y = torch.where(action == 3, cand_y + 1, cand_y)

        invalid = (cand_x < 0) | (cand_x >= self.size) | (cand_y < 0) | (cand_y >= self.size)

        # 合法は反映、不合法は元の位置のまま
        cand_x = torch.clamp(cand_x, 0, self.size - 1)
        cand_y = torch.clamp(cand_y, 0, self.size - 1)

        new_pos[:, 0] = torch.where(invalid, x, cand_x)
        new_pos[:, 1] = torch.where(invalid, y, cand_y)

        return new_pos, invalid

    def step(self, action_chaser, action_runner):
        """
        1ステップ進める。
        - 鬼の盤外行動には invalid_penalty を与える
        - 距離が縮んだら＋、伸びたら－（dist_shaping）
        """
        d_prev = self.manhattan().float()

        self.steps += 1

        self.chaser, invalidC = self._apply_action(self.chaser, action_chaser)
        self.runner, _        = self._apply_action(self.runner, action_runner)

        d_next = self.manhattan().float()

        caught  = (self.chaser[:, 0] == self.runner[:, 0]) & (self.chaser[:, 1] == self.runner[:, 1])
        timeout = (self.steps >= self.max_steps)
        done    = caught | timeout

        # 基本：時間ペナルティ
        reward = torch.full((self.num_envs,), self.step_penalty, dtype=torch.float32, device=self.device)

        # 距離差報酬：近づいたら＋、離れたら－
        reward = reward + self.dist_shaping * (d_prev - d_next)

        # 盤外行動の罰
        reward = reward + self.invalid_penalty * invalidC.float()

        # 捕獲は上書き
        reward = torch.where(caught, self._catch_reward_t, reward)

        obs_next = self.obs_chaser()
        return obs_next, reward, done
