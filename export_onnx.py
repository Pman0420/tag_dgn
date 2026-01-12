import os
import glob
import re
import torch

from dqn import QNet

OBS_DIM = 5
HIDDEN = 256
ACT_DIM = 5

OPSET = 17  # Unity Sentis は基本的に高めでもOK。問題あれば 15 に下げる

def export_one(pth_path: str, onnx_path: str, device: str = "cpu"):
    # モデル構築
    qnet = QNet(in_dim=OBS_DIM, hidden=HIDDEN, out_dim=ACT_DIM).to(device)
    sd = torch.load(pth_path, map_location=device)
    qnet.load_state_dict(sd)
    qnet.eval()

    # ダミー入力（batch=1）
    dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32, device=device)

    # ONNXエクスポート
    # ※ここでは external data を使わず 1ファイルに埋め込み（qnet.onnx.data を作りにくくする）
    torch.onnx.export(
        qnet,
        dummy,
        onnx_path,
        input_names=["obs"],
        output_names=["q"],
        opset_version=OPSET,
        do_constant_folding=True,
        dynamic_axes={
            "obs": {0: "batch"},
            "q": {0: "batch"},
        },
    )

    print(f"[OK] {pth_path} -> {onnx_path}")

def main():
    print("=== export_onnx_all.py ===")

    # 変換対象の探索
    # 例: qnet_step_50000.pth ... qnet_step_400000.pth, そして qnet.pth
    pths = []
    pths += sorted(glob.glob("qnet_step_*.pth"))

    if os.path.exists("qnet.pth"):
        pths.append("qnet.pth")

    if not pths:
        print("[ERROR] 変換対象が見つかりません: qnet_step_*.pth / qnet.pth")
        return

    # 出力フォルダ
    out_dir = "onnx_exports"
    os.makedirs(out_dir, exist_ok=True)

    # CPUで出力（安定）
    device = "cpu"

    # step番号でソート（qnet_step_50000.pth の 50000 を抽出して数値順）
    def step_key(path: str):
        m = re.search(r"qnet_step_(\d+)\.pth", path)
        if m:
            return int(m.group(1))
        # qnet.pth は最後に
        return 10**18

    pths = sorted(set(pths), key=step_key)

    print("found checkpoints:")
    for p in pths:
        print(" -", p)

    # 一括変換
    for p in pths:
        base = os.path.basename(p)

        if base == "qnet.pth":
            onnx_name = "qnet_final.onnx"
        else:
            # qnet_step_50000.pth -> qnet_50000.onnx
            m = re.search(r"qnet_step_(\d+)\.pth", base)
            step = m.group(1) if m else "unknown"
            onnx_name = f"qnet_{step}.onnx"

        onnx_path = os.path.join(out_dir, onnx_name)
        export_one(p, onnx_path, device=device)

    print("\n=== done ===")
    print(f"ONNX outputs are in: ./{out_dir}/")
    print("Unityに入れるのは基本 .onnx のみです（このスクリプトは .data を作らない想定）。")

if __name__ == "__main__":
    main()
