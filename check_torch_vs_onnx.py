import numpy as np
import torch
import onnxruntime as ort

from dqn import QNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

fixed = np.array([
    [0.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 1.0, 0.5, 0.7777778, -0.2222222],
    [0.5555556, 0.5555556, 0.0, 0.0, 0.0],
], dtype=np.float32)

def argmax(q):
    return int(np.argmax(q))

def main():
    ckpt_pth = "qnet_step_400000.pth"
    onnx_path = r"onnx_exports\qnet_50000.onnx"

    # Torch
    qnet = QNet(in_dim=5, hidden=256, out_dim=5).to(device)
    qnet.load_state_dict(torch.load(ckpt_pth, map_location=device))
    qnet.eval()
    with torch.no_grad():
        t_out = qnet(torch.from_numpy(fixed).to(device)).cpu().numpy()

    # ONNXRuntime
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    o_out = sess.run([out_name], {in_name: fixed})[0]

    print("=== Torch ===")
    for i in range(3):
        print(f"obs{i} -> a={argmax(t_out[i])} q={t_out[i]}")

    print("\n=== ONNXRuntime ===")
    for i in range(3):
        print(f"obs{i} -> a={argmax(o_out[i])} q={o_out[i]}")

    print("\nmax|Torch-ONNX| =", np.abs(t_out - o_out).max())

if __name__ == "__main__":
    main()
