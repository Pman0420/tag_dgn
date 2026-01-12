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

    # ランダム行動
    rand_actions = torch.randint(0, 5, (N,), device=obs.device)

    # Q値に基づく貪欲行動
    q = qnet(obs)  # (N,5)
    greedy = torch.argmax(q, dim=1)

    # ε-greedy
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
    p_best: float = 0.75,      # 最善（距離最大）を選ぶ確率
    p_random: float = 0.10,    # 完全ランダムにする確率
    p_stay: float = 0.08,      # 強制 stay 確率
    topk: int = 3,             # 上位K手から選ぶ（強すぎ緩和）
    move_penalty: float = 0.15 # 動くこと自体のコスト（stay優遇）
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

    # 候補行動による次位置 (N,5)
    nx = torch.stack([rx - 1, rx + 1, rx,     rx,     rx], dim=1)
    ny = torch.stack([ry,     ry,     ry - 1, ry + 1, ry], dim=1)

    # 盤内判定 (N,5)
    valid = (0 <= nx) & (nx < size) & (0 <= ny) & (ny < size)

    # 距離 (N,5)
    dist = (nx - cx.unsqueeze(1)).abs() + (ny - cy.unsqueeze(1)).abs()

    # 無効行動は極小にして選ばれないようにする
    dist = torch.where(valid, dist, torch.full_like(dist, -10_000))

    # 動きコスト：stay(4) 以外を少し損にする
    move = torch.tensor([1, 1, 1, 1, 0], device=device).view(1, 5)
    score = dist - move_penalty * move

    # 最善手（score最大）
    best_action = score.argmax(dim=1)  # (N,)

    # 上位K手からランダム
    K = min(max(1, topk), 5)
    topv, topi = torch.topk(score, k=K, dim=1)  # (N,K)
    pick = torch.randint(0, K, (N,), device=device)
    topk_action = topi[torch.arange(N, device=device), pick]

    # 完全ランダム（盤外はstayへ）
    rand_action = torch.randint(0, 5, (N,), device=device)
    rand_valid = valid[torch.arange(N, device=device), rand_action]
    rand_action = torch.where(rand_valid, rand_action, torch.full_like(rand_action, 4))

    # 混合：stay / random / best / topk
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
# 固定初期配置での評価（shaping完全OFF）
# =========================
@torch.no_grad()
def evaluate_fixed_start(qnet, device, runner_cfg_eval, episodes=200, max_steps=200):
    """
    固定初期配置で「何ステップで捕まえるか」を測る評価
    戻り値: catch_rate, avg_steps_caught, failed
    """
    env = VecTagEnv(
        num_envs=1, size=10, max_steps=max_steps, device=device,
        step_penalty=0.0,
        catch_reward=1.0,
        invalid_penalty=0.0,
        dist_shaping=0.0,
    )

    catch_steps = []
    failed = 0

    for _ in range(episodes):
        # 固定スタート
        env.chaser[0] = torch.tensor([0, 0], device=device)
        env.runner[0] = torch.tensor([9, 9], device=device)
        env.steps[0] = 0

        obs = env.obs_chaser()

        caught = False
        for t in range(max_steps):
            aC = choose_actions_batch(qnet, obs, epsilon=0.0)
            aR = runner_policy_rule(env, size=10, device=device, **runner_cfg_eval)

            obs, reward, done = env.step(aC, aR)

            # done は timeout でも True になるので、捕獲を明示判定する
            caught_now = (env.chaser[0, 0] == env.runner[0, 0]) & (env.chaser[0, 1] == env.runner[0, 1])
            if bool(caught_now.item()):
                catch_steps.append(t + 1)
                caught = True
                break

            # タイムアウトなら打ち切り（捕獲扱いにしない）
            if bool(done.item()):  # timeout の可能性
                break

        if not caught:
            failed += 1

    catch_rate = len(catch_steps) / episodes
    avg_steps_caught = float(np.mean(catch_steps)) if catch_steps else float("inf")
    return catch_rate, avg_steps_caught, failed

# =========================
# 学習済みモデルの評価（Unity見た目寄り＋平均捕獲ステップ）
# =========================
@torch.no_grad()
def evaluate_policy(
    qnet, device, size, obs_dim, runner_cfg_eval,
    num_envs_eval=1024, steps_eval=10,
    episodes_for_mean=50, max_steps=200
):
    """
    1) 並列環境で短い区間の catch_rate（各ステップで捕獲が発生した割合）
       ※ done になった env は即 reset して評価区間を安定化
    2) 1環境で「捕獲までの平均ステップ」と「成功率」を測る
    """

    # (1) catch_rate（短い区間）
    eval_env = VecTagEnv(
        num_envs=num_envs_eval, size=size, max_steps=max_steps, device=device,
        step_penalty=-0.01, catch_reward=5.0, invalid_penalty=-0.2, dist_shaping=0.002
    )
    obs = eval_env.reset()
    assert obs.shape[1] == obs_dim, f"obs dim must be {obs_dim}, got {obs.shape}"

    catch_rates = []
    for _ in range(steps_eval):
        aC = choose_actions_batch(qnet, obs, epsilon=0.0)
        aR = runner_policy_rule(eval_env, size=size, device=device, **runner_cfg_eval)
        obs, reward, done = eval_env.step(aC, aR)

        # 捕獲判定は「位置一致」で行う（reward依存をやめる）
        caught_now = (eval_env.chaser[:, 0] == eval_env.runner[:, 0]) & \
                     (eval_env.chaser[:, 1] == eval_env.runner[:, 1])
        catch_rates.append(caught_now.float().mean().item())

        # done env は即 reset（timeout と caught のどちらでも）
        if done.any():
            obs = eval_env.reset(mask=done)

    # (2) mean steps（1環境×複数エピソード）
    one_env = VecTagEnv(
        num_envs=1, size=size, max_steps=max_steps, device=device,
        step_penalty=-0.01, catch_reward=5.0, invalid_penalty=-0.2, dist_shaping=0.002
    )

    steps_success = []
    steps_all = []

    for _ in range(episodes_for_mean):
        o = one_env.reset()
        caught = False

        for t in range(max_steps):
            aC = choose_actions_batch(qnet, o, epsilon=0.0)
            aR = runner_policy_rule(one_env, size=size, device=device, **runner_cfg_eval)
            o, r, done = one_env.step(aC, aR)

            caught_now = (one_env.chaser[0, 0] == one_env.runner[0, 0]) & \
                         (one_env.chaser[0, 1] == one_env.runner[0, 1])

            if bool(caught_now.item()):
                steps_success.append(t + 1)
                steps_all.append(t + 1)
                caught = True
                break

            if bool(done.item()):  # timeout
                break

        if not caught:
            steps_all.append(max_steps)

    success_rate = len(steps_success) / episodes_for_mean
    mean_steps_success = float(np.mean(steps_success)) if steps_success else float("inf")
    mean_steps_all = float(np.mean(steps_all))
    std_steps_all = float(np.std(steps_all))

    # 互換性のため、元の返り値構造を維持したいなら mean_steps_all / std_steps_all を返すのが無難
    # ただし表示名は "mean_steps_all" 等にした方が誤解がない
    return catch_rates, mean_steps_all, std_steps_all, success_rate, mean_steps_success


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
    # 学習中の runner 強さ（弱めスタート推奨）
    runner_cfg_train = dict(
        p_best=0.70,
        p_random=0.15,
        p_stay=0.10,
        topk=3,
        move_penalty=0.15,
    )

    # 評価時（少しだけ強め）
    runner_cfg_eval = dict(
        p_best=0.80,
        p_random=0.10,
        p_stay=0.06,
        topk=3,
        move_penalty=0.10,
    )

    print("main() started")
    print("env_tag_vec loaded from:", env_tag_vec.__file__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # =========================
    # ハイパーパラメータ
    # =========================
    num_envs = 1024
    size = 10
    obs_dim = 5

    gamma = 0.99
    batch_size = 4096
    lr = 1e-3

    # 学習総量（まずは400kまで）
    total_env_steps = 10000_000

    # ターゲットネット更新間隔（ループ回数）
    target_update_interval = 2000

    # 保存（50,000刻み）
    save_points = list(range(50_000, total_env_steps + 1, 50_000))
    next_save_i = 0
    print("save_points:", save_points)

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

    # =========================
    # 初期観測
    # =========================
    obs = env.reset()
    print("DEBUG obs.shape:", obs.shape)
    assert obs.shape[1] == obs_dim, f"obs dim must be {obs_dim}, got {obs.shape}"

    global_step = 0
    loop = 0
    qnet.train()

    # =========================
    # 学習ループ
    # =========================
    while global_step < total_env_steps:
        loop += 1
        global_step += num_envs
        eps = epsilon_by_step(global_step)

        aC = choose_actions_batch(qnet, obs, eps)
        aR = runner_policy_rule(env, size=size, device=device, **runner_cfg_train)

        next_obs, reward, done = env.step(aC, aR)

        # dtypeを揃えてメモリ節約（ReplayBuffer実装によるが安全）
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

        # --- 学習更新 ---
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

        # --- ログ ---
        if loop % 200 == 0:
            stay, inc, dec, mean_dd = runner_stats(env, aR, size)
            print(
                f"env_steps={global_step:8d} eps={eps:.3f} buffer={len(buffer)} "
                f"runner(stay={stay:.2f} inc={inc:.2f} dec={dec:.2f} mean_dd={mean_dd:+.2f})"
            )

        # --- 保存（50k刻み） ---
        while next_save_i < len(save_points) and global_step >= save_points[next_save_i]:
            sp = save_points[next_save_i]
            ckpt = f"qnet_step_{sp}.pth"
            torch.save(qnet.state_dict(), ckpt)
            print("saved:", ckpt)
            next_save_i += 1

        # --- target更新 ---
        if loop % target_update_interval == 0:
            target.load_state_dict(qnet.state_dict())

    # =========================
    # 評価
    # =========================
    print("\n=== evaluation (policy) ===")
    qnet.eval()

    catch_rates, mean_steps, std_steps, success_rate, mean_steps_success = evaluate_policy(
        qnet, device=device, size=size, obs_dim=obs_dim, runner_cfg_eval=runner_cfg_eval,
        num_envs_eval=1024, steps_eval=50,
        episodes_for_mean=50, max_steps=200
    )

    for t, cr in enumerate(catch_rates):
        print(f"t={t:2d} catch_rate={cr:.3f}")

    print(f"mean_steps_all={mean_steps:.1f} std_all={std_steps:.1f}")
    print(f"success_rate={success_rate:.3f} mean_steps_success={mean_steps_success:.1f}")

    # =========================
    # 最終保存（Unity/ONNX用）
    # =========================
    torch.save(qnet.state_dict(), "qnet.pth")
    print("saved: qnet.pth")

if __name__ == "__main__":
    main()
