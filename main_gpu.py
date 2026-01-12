import time
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

import env_tag_vec
from env_tag_vec import VecTagEnv
from dqn import QNet
from replay_buffer import ReplayBuffer

# =========================
# 乱数固定（再現性）
# =========================
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)

# =========================
# ε-greedy の ε をステップ数から決める
# =========================
def epsilon_by_step(step, eps_start=1.0, eps_end=0.05, eps_decay=400000):
    return eps_end + (eps_start - eps_end) * np.exp(-step / eps_decay)

# =========================
# バッチで行動選択（GPU上の obs を受け取る）
# =========================
@torch.no_grad()
def choose_actions_batch(qnet, obs, epsilon):
    """
    obs: (N, obs_dim) torch tensor (GPU)
    return: (N,) long actions
    """
    N = obs.shape[0]

    rand_actions = torch.randint(0, 5, (N,), device=obs.device)
    q = qnet(obs)  # (N,5)
    greedy = torch.argmax(q, dim=1)

    mask = (torch.rand((N,), device=obs.device) < float(epsilon))
    act = torch.where(mask, rand_actions, greedy)
    return act.long()

# =========================
# 逃げのルール（手加減あり）
# =========================
@torch.no_grad()
def runner_policy_rule(
    env,
    size: int,
    device,
    p_best: float = 0.75,
    p_random: float = 0.10,
    p_stay: float = 0.08,
    topk: int = 3,
    move_penalty: float = 0.15
):
    """
    action: 0 up(x-1), 1 down(x+1), 2 left(y-1), 3 right(y+1), 4 stay
    想定: env.runner, env.chaser が shape (N,2) の int tensor
    """
    runner = env.runner  # (N,2)
    chaser = env.chaser  # (N,2)
    N = runner.shape[0]

    rx = runner[:, 0]
    ry = runner[:, 1]
    cx = chaser[:, 0]
    cy = chaser[:, 1]

    nx = torch.stack([rx - 1, rx + 1, rx,     rx,     rx], dim=1)
    ny = torch.stack([ry,     ry,     ry - 1, ry + 1, ry], dim=1)

    valid = (0 <= nx) & (nx < size) & (0 <= ny) & (ny < size)

    dist = (nx - cx.unsqueeze(1)).abs() + (ny - cy.unsqueeze(1)).abs()
    dist = torch.where(valid, dist, torch.full_like(dist, -10_000))

    move = torch.tensor([1, 1, 1, 1, 0], device=device).view(1, 5)
    score = dist - move_penalty * move

    best_action = score.argmax(dim=1)

    K = min(max(1, topk), 5)
    topv, topi = torch.topk(score, k=K, dim=1)
    pick = torch.randint(0, K, (N,), device=device)
    topk_action = topi[torch.arange(N, device=device), pick]

    rand_action = torch.randint(0, 5, (N,), device=device)
    rand_valid = valid[torch.arange(N, device=device), rand_action]
    rand_action = torch.where(rand_valid, rand_action, torch.full_like(rand_action, 4))

    u = torch.rand((N,), device=device)
    aR = torch.where(
        u < p_stay, torch.full_like(best_action, 4),
        torch.where(
            u < p_stay + p_random, rand_action,
            torch.where(
                u < p_stay + p_random + p_best, best_action, topk_action
            )
        )
    )
    return aR.long()

# =========================
# runner の強さ診断ログ
# =========================
@torch.no_grad()
def runner_stats(env, aR, size):
    runner = env.runner
    chaser = env.chaser
    rx, ry = runner[:, 0], runner[:, 1]
    cx, cy = chaser[:, 0], chaser[:, 1]

    d0 = (rx - cx).abs() + (ry - cy).abs()

    nx = rx.clone()
    ny = ry.clone()
    nx = torch.where(aR == 0, rx - 1, nx)
    nx = torch.where(aR == 1, rx + 1, nx)
    ny = torch.where(aR == 2, ry - 1, ny)
    ny = torch.where(aR == 3, ry + 1, ny)

    nx = nx.clamp(0, size - 1)
    ny = ny.clamp(0, size - 1)

    d1 = (nx - cx).abs() + (ny - cy).abs()

    stay_rate = (aR == 4).float().mean().item()
    inc_rate = (d1 > d0).float().mean().item()
    dec_rate = (d1 < d0).float().mean().item()
    mean_dd = (d1.float() - d0.float()).mean().item()
    return stay_rate, inc_rate, dec_rate, mean_dd

def main():
    # ====== 実験条件（GPU版）======
    # 公平比較のため「同じ実時間」で止める
    TIME_LIMIT_SEC = 60.0

    runner_cfg_train = dict(
        p_best=0.70,
        p_random=0.15,
        p_stay=0.10,
        topk=3,
        move_penalty=0.15,
    )

    print("main_gpu.py started")
    print("env_tag_vec loaded from:", env_tag_vec.__file__)

    # GPU優先（なければCPUへ）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # =========================
    # ハイパーパラメータ
    # =========================
    num_envs = 1024  # GPU並列
    size = 10
    obs_dim = 5

    gamma = 0.99
    batch_size = 4096
    lr = 1e-3

    # =========================
    # 環境生成（学習用）
    # =========================
    env = VecTagEnv(
        num_envs=num_envs, size=size, max_steps=200, device=device,
        step_penalty=-0.01,
        catch_reward=5.0,
        invalid_penalty=-0.2,
        dist_shaping=0.002
    )

    # =========================
    # ネットワーク
    # =========================
    qnet = QNet(in_dim=obs_dim, hidden=256, out_dim=5).to(device)
    target = QNet(in_dim=obs_dim, hidden=256, out_dim=5).to(device)
    target.load_state_dict(qnet.state_dict())

    optimizer = optim.Adam(qnet.parameters(), lr=lr)
    buffer = ReplayBuffer(capacity=300000, obs_dim=obs_dim)

    obs = env.reset()
    assert obs.shape[1] == obs_dim, f"obs dim must be {obs_dim}, got {obs.shape}"

    global_step = 0
    loop = 0
    tips = 0

    # throughput計測用
    t0 = time.perf_counter()
    last_t = t0
    last_steps = 0
    last_tips = 0

    qnet.train()

    target_update_interval = 2000

    while True:
        loop += 1
        global_step += num_envs
        eps = epsilon_by_step(global_step)

        aC = choose_actions_batch(qnet, obs, eps)
        aR = runner_policy_rule(env, size=size, device=device, **runner_cfg_train)

        next_obs, reward, done = env.step(aC, aR)

        # tips加算（終了したエピソード数）
        tips += int(done.sum().item())

        buffer.push_batch(
            obs.detach().cpu().numpy().astype(np.float32),
            aC.detach().cpu().numpy().astype(np.int64),
            reward.detach().cpu().numpy().astype(np.float32),
            next_obs.detach().cpu().numpy().astype(np.float32),
            done.detach().cpu().numpy().astype(np.float32),
        )

        if done.any():
            env.reset(mask=done)
            next_obs = env.obs_chaser()

        obs = next_obs

        if len(buffer) >= batch_size:
            s, a, r, ns, d = buffer.sample(batch_size)

            s  = torch.from_numpy(s).to(device)
            ns = torch.from_numpy(ns).to(device)
            a  = torch.from_numpy(a).to(device).long().unsqueeze(1)
            r  = torch.from_numpy(r).to(device).float().unsqueeze(1)
            d  = torch.from_numpy(d).to(device).float().unsqueeze(1)

            q_sa = qnet(s).gather(1, a)

            with torch.no_grad():
                max_next_q = target(ns).max(dim=1, keepdim=True)[0]
                target_q = r + (1.0 - d) * gamma * max_next_q

            loss = F.smooth_l1_loss(q_sa, target_q)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if loop % 200 == 0:
            now = time.perf_counter()
            dt = now - last_t
            total_dt = now - t0

            d_steps = global_step - last_steps
            d_tips  = tips - last_tips

            tips_per_sec = d_tips / dt if dt > 0 else 0.0
            steps_per_sec = d_steps / dt if dt > 0 else 0.0
            tips_per_sec_total = tips / total_dt if total_dt > 0 else 0.0
            steps_per_sec_total = global_step / total_dt if total_dt > 0 else 0.0

            stay, inc, dec, mean_dd = runner_stats(env, aR, size)
            print(
                f"[GPU] env_steps={global_step:9d} tips={tips:9d} eps={eps:.3f} buffer={len(buffer)} | "
                f"tips/s={tips_per_sec:8.1f} steps/s={steps_per_sec:10.1f} | "
                f"tips/s_total={tips_per_sec_total:8.1f} steps/s_total={steps_per_sec_total:10.1f} | "
                f"runner(stay={stay:.2f} inc={inc:.2f} dec={dec:.2f} mean_dd={mean_dd:+.2f})"
            )

            last_t = now
            last_steps = global_step
            last_tips = tips

        if loop % target_update_interval == 0:
            target.load_state_dict(qnet.state_dict())

        # 時間で停止（公平比較用）
        if (time.perf_counter() - t0) >= TIME_LIMIT_SEC:
            break

    # 最終サマリ
    elapsed = time.perf_counter() - t0
    print("\n=== GPU RUN SUMMARY ===")
    print(f"elapsed_sec={elapsed:.2f}")
    print(f"total_tips={tips}")
    print(f"tips_per_sec={tips/elapsed:.2f}")
    print(f"total_env_steps={global_step}")
    print(f"env_steps_per_sec={global_step/elapsed:.2f}")

if __name__ == "__main__":
    main()
