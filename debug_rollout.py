import time
import numpy as np
import torch

from env_tag_vec import VecTagEnv
from dqn import QNet

# main.py と同じ runner_policy_rule を使う前提
# もし runner_policy_rule を別ファイルに切り出しているなら import を合わせてください
from main import runner_policy_rule


# ====== 盤面表示 ======
def render_ascii(size, cx, cy, rx, ry):
    grid = [["." for _ in range(size)] for _ in range(size)]
    grid[rx][ry] = "R"
    grid[cx][cy] = "C" if (cx, cy) != (rx, ry) else "X"
    return "\n".join(" ".join(row) for row in grid)


def argmax_valid(q, cx, cy, size):
    # 0 up(x-1), 1 down(x+1), 2 left(y-1), 3 right(y+1), 4 stay
    valid = [True] * 5
    valid[0] = (cx > 0)
    valid[1] = (cx < size - 1)
    valid[2] = (cy > 0)
    valid[3] = (cy < size - 1)
    valid[4] = True

    best_i = 4
    best_v = -1e9
    for i in range(5):
        if not valid[i]:
            continue
        if q[i] > best_v:
            best_v = q[i]
            best_i = i
    return best_i


def format_obs(obs_1x5: torch.Tensor):
    # obs: (1,5)
    o = obs_1x5[0].detach().cpu().numpy()
    return f"[x={o[0]:.3f}, y={o[1]:.3f}, d={o[2]:.3f}, dx={o[3]:+.3f}, dy={o[4]:+.3f}]"


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    size = 10
    obs_dim = 5

    # runner の強さ（評価用：main.py の runner_cfg_eval と同じ）
    runner_cfg_eval = dict(
        p_best=0.80,
        p_random=0.10,
        p_stay=0.06,
        topk=3,
        move_penalty=0.10,
    )

    # ====== デバッグ環境（学習と合わせるのが推奨） ======
    env = VecTagEnv(
        num_envs=1, size=size, max_steps=200, device=device,
        step_penalty=-0.01,
        catch_reward=5.0,
        invalid_penalty=-0.2,
        dist_shaping=0.002
    )

    # ====== 学習済み重みロード ======
    ckpt = "qnet_step_500000.pth"  # ここを切り替えて確認
    qnet = QNet(in_dim=obs_dim, hidden=256, out_dim=5).to(device)
    qnet.load_state_dict(torch.load(ckpt, map_location=device))
    qnet.eval()
    print("loaded:", ckpt)

    # ====== 初期化 ======
    obs = env.reset()  # (1,5)
    steps = 0

    print("\n[debug_rollout] start")
    print("initial obs:", format_obs(obs))
    print("runner_cfg_eval:", runner_cfg_eval)

    # 手動で止めたいなら while True のままでOK
    while True:
        # 現在座標
        cx = int(env.chaser[0, 0].item())
        cy = int(env.chaser[0, 1].item())
        rx = int(env.runner[0, 0].item())
        ry = int(env.runner[0, 1].item())
        dist = abs(cx - rx) + abs(cy - ry)

        # 推論（Q）
        q = qnet(obs)[0].detach().cpu().numpy()  # (5,)
        action_raw = int(np.argmax(q))
        action_safe = argmax_valid(q, cx, cy, size)

        # runner 方策（env/size/device/cfg 統一）
        aR = runner_policy_rule(env, size=size, device=device, **runner_cfg_eval)  # (1,)

        # 1ステップ進める
        next_obs, reward, done = env.step(
            torch.tensor([action_safe], device=device),
            aR
        )

        # 次状態の座標（DONE判定や表示用）
        cx2 = int(env.chaser[0, 0].item())
        cy2 = int(env.chaser[0, 1].item())
        rx2 = int(env.runner[0, 0].item())
        ry2 = int(env.runner[0, 1].item())

        # 表示
        print("\n" + "=" * 50)
        print(f"step={steps:3d}")
        print(f"C=({cx},{cy}) -> ({cx2},{cy2})   R=({rx},{ry}) -> ({rx2},{ry2})   dist={dist}")
        print("obs :", format_obs(obs))
        print(f"q   : {np.array2string(q, precision=4, floatmode='fixed')}")
        print(f"action_raw={action_raw}  action_safe={action_safe}  aR={int(aR.item())}")
        print(f"reward={float(reward.item()):+.4f}  done={bool(done.item())}")
        print(render_ascii(size, cx2, cy2, rx2, ry2))

        obs = next_obs
        steps += 1

        # 終了条件
        if bool(done.item()):
            caught = (cx2 == rx2 and cy2 == ry2)
            print("\nDONE:", "CAUGHT" if caught else "TIMEOUT")
            break

        time.sleep(0.2)  # 見やすさ優先（不要なら0に）


if __name__ == "__main__":
    main()
