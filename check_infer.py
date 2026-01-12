import os
import numpy as np
import torch

from dqn import QNet

# ====== ここをあなたの保存名に合わせる ======
CANDIDATES = [
    "qnet_step_50000.pth",
    "qnet_step_100000.pth",
    "qnet_step_150000.pth",
    "qnet_final.pth",
    "qnet.pth",
]

OBS_DIM = 5
HIDDEN = 256
ACT_DIM = 5

def load_qnet(path, device):
    qnet = QNet(in_dim=OBS_DIM, hidden=HIDDEN, out_dim=ACT_DIM).to(device)
    sd = torch.load(path, map_location=device)
    qnet.load_state_dict(sd)
    qnet.eval()
    return qnet

def infer(qnet, obs5, device):
    x = torch.tensor(obs5, dtype=torch.float32, device=device).view(1, OBS_DIM)
    with torch.no_grad():
        q = qnet(x).detach().cpu().numpy().reshape(-1)
    return q

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # Unity側と同じスケールの入力を用意（例）
    # [xNorm, yNorm, dNorm, dx, dy]
    test_obs = [
        [0.0, 0.0, 18.0/(2*9), (9-0)/9.0, (9-0)/9.0],   # C=(0,0), R=(9,9)
        [0.0, 9/9.0, 9.0/(2*9), (7-0)/9.0, (7-9)/9.0],  # C=(0,9), R=(7,7) など
        [5/9.0, 5/9.0, 0.0, 0.0, 0.0],                  # 同位置
    ]

    # 実在するモデルだけ拾う
    paths = [p for p in CANDIDATES if os.path.exists(p)]
    if not paths:
        print("No model files found. Place one of:", CANDIDATES)
        return

    print("found models:")
    for p in paths:
        print(" -", p)

    # 各モデルで同じ入力を推論
    for p in paths:
        qnet = load_qnet(p, device)
        print("\n=== model:", p, "===")
        for i, obs in enumerate(test_obs):
            q = infer(qnet, obs, device)
            a = int(np.argmax(q))
            q_str = ", ".join([f"{v:+.4f}" for v in q])
            print(f"obs{i}: {obs} -> action={a} q=[{q_str}]")

if __name__ == "__main__":
    main()
