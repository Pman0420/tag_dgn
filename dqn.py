import torch
import torch.nn as nn

class QNet(nn.Module):
    """
    DQNのQ関数近似ネットワーク
    入力: 観測ベクトル (in_dim)
    出力: 行動5種の Q値 (out_dim=5)
    """
    def __init__(self, in_dim=5, hidden=256, out_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)
