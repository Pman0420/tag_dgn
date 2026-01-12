# eval_checkpoints.py
# 保存済み checkpoint(qnet_step_XXXX.pth) を順番にロードして評価し、CSVに出力する（並列高速版）

import os
import re
import glob
import csv
import numpy as np
import torch

from env_tag_vec import VecTagEnv
from main import choose_actions_batch, runner_policy_rule
from dqn import QNet


def extract_step_from_filename(path: str) -> int:
    m = re.search(r"qnet_step_(\d+)\.pth$", os.path.basename(path))
    if not m:
        raise ValueError(f"invalid checkpoint name: {path}")
    return int(m.group(1))


def evaluate_fixed_start_parallel(
    qnet,
    env,                 # VecTagEnv(num_envs=N) を外から渡して使い回す
    device,
    runner_cfg_eval,
    episodes=200,
    max_steps=200,
    size=10,
):
    """
    固定初期配置で「捕まえるまでの手数」を測る（並列版）

    戻り値:
      success_rate,
      mean_steps_all, std_steps_all,
      mean_steps_success
    """

    num_envs = env.num_envs
    steps_all = []
    steps_success = []
    success = 0

    # episodes を num_envs ごとのバッチで回す
    remaining = episodes

    with torch.inference_mode():
        while remaining > 0:
            batch = min(num_envs, remaining)

            # ---- 固定初期配置を batch 分だけセット ----
            # env 内部テンソルが [num_envs, 2] 前提
            # batch 未満の部分がある場合でも、安全のため全要素をセットしてから使う
            env.chaser[:] = torch.tensor([0, 0], device=device)
            env.runner[:] = torch.tensor([size - 1, size - 1], device=device)
            env.steps[:] = 0

            # 「このバッチで有効なのは先頭 batch 本だけ」というマスク
            active = torch.zeros(num_envs, dtype=torch.bool, device=device)
            active[:batch] = True

            # まだ捕まっていない（かつ有効）環境
            alive = active.clone()

            # 初期観測
            obs = env.obs_chaser()  # shape: [num_envs, obs_dim]

            # 各環境の「捕獲ステップ」を max_steps で初期化（捕まらない場合は max_steps のまま）
            caught_step = torch.full((num_envs,), max_steps, dtype=torch.long, device=device)
            caught_flag = torch.zeros(num_envs, dtype=torch.bool, device=device)

            for t in range(max_steps):
                if not alive.any():
                    break

                # 行動選択（全 env まとめて推論）
                aC = choose_actions_batch(qnet, obs, epsilon=0.0)
                aR = runner_policy_rule(env, size=size, device=device, **runner_cfg_eval)

                obs, reward, done = env.step(aC, aR)

                # ---- 捕獲判定：catch_reward=5.0 を想定して reward > 1.0 ----
                # ※ done が「時間切れ」でも立つ設計だと混ざるので reward で判定するのが堅い
                caught_now = (reward > 1.0).view(-1)

                # いま初めて捕獲した環境だけ記録
                first_catch = caught_now & alive & (~caught_flag)
                if first_catch.any():
                    caught_flag[first_catch] = True
                    caught_step[first_catch] = t + 1

                # 捕獲した env は以降進める必要なし
                alive = alive & (~caught_now)

            # バッチ分だけ集計（先頭 batch 本）
            cs = caught_step[:batch].detach().cpu().numpy()
            cf = caught_flag[:batch].detach().cpu().numpy()

            steps_all.extend(cs.tolist())
            steps_success.extend(cs[cf].tolist())
            success += int(cf.sum())

            remaining -= batch

    success_rate = success / episodes
    mean_all = float(np.mean(steps_all))
    std_all = float(np.std(steps_all))
    mean_success = float(np.mean(steps_success)) if len(steps_success) > 0 else float("inf")
    return success_rate, mean_all, std_all, mean_success


def main():
    # device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("cuda device name =", torch.cuda.get_device_name(0))

    # runner 設定（あなたのログの値を踏襲）
    runner_cfg_eval = {
        "p_best": 0.8,
        "p_random": 0.1,
        "p_stay": 0.06,
        "topk": 3,
        "move_penalty": 0.1,
    }

    # 環境・観測
    size = 10
    obs_dim = 5
    max_steps = 200

    # ここが速度に直結：並列数（GPUなら 512～4096 くらいまで上げても良い）
    num_envs_eval = 1024

    # 何回平均を取るか（200 のままでOK。速いなら増やしても良い）
    episodes = 200

    # checkpoint を列挙
    ckpts = glob.glob("qnet_step_*.pth")
    if not ckpts:
        raise RuntimeError("qnet_step_*.pth が見つかりません。実行ディレクトリを確認してください。")

    ckpts = sorted(ckpts, key=extract_step_from_filename)
    print("found checkpoints:", len(ckpts))
    print("first:", ckpts[0], "last:", ckpts[-1])

    # モデル
    qnet = QNet(in_dim=obs_dim, out_dim=5).to(device)
    qnet.eval()

    # 評価用 env は1回作って使い回す（高速化）
    env = VecTagEnv(
        num_envs=num_envs_eval, size=size, max_steps=max_steps, device=device,
        step_penalty=-0.01, catch_reward=5.0, invalid_penalty=-0.2, dist_shaping=0.002
    )

    out_csv = "eval_checkpoints.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["train_step", "success_rate", "mean_steps_all", "std_steps_all", "mean_steps_success"])

        for path in ckpts:
            step = extract_step_from_filename(path)

            state = torch.load(path, map_location=device)
            qnet.load_state_dict(state)
            qnet.eval()

            success_rate, mean_all, std_all, mean_success = evaluate_fixed_start_parallel(
                qnet,
                env=env,
                device=device,
                runner_cfg_eval=runner_cfg_eval,
                episodes=episodes,
                max_steps=max_steps,
                size=size,
            )

            print(
                f"step={step:>9d}  success={success_rate:.3f}  "
                f"mean_all={mean_all:.1f}  std_all={std_all:.1f}  mean_succ={mean_success:.1f}"
            )
            writer.writerow([step, success_rate, mean_all, std_all, mean_success])

    print("saved:", out_csv)


if __name__ == "__main__":
    main()
