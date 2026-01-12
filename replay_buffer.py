import numpy as np

class ReplayBuffer:
    """
    経験再生バッファ（リングバッファ）
    - push_batch: (N,dim) をまとめて追加
    - sample: ランダムにバッチ取得
    """
    def __init__(self, capacity=300000, obs_dim=5):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)

        self.s  = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.a  = np.zeros((self.capacity,), dtype=np.int64)
        self.r  = np.zeros((self.capacity,), dtype=np.float32)
        self.ns = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.d  = np.zeros((self.capacity,), dtype=np.float32)

        self.idx = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def push_batch(self, s, a, r, ns, d):
        """
        s:  (N,obs_dim)
        a:  (N,)
        r:  (N,)
        ns: (N,obs_dim)
        d:  (N,)
        """
        n = s.shape[0]
        assert s.shape[1] == self.obs_dim, f"obs_dim mismatch: {s.shape} vs {self.obs_dim}"
        assert ns.shape[1] == self.obs_dim, f"obs_dim mismatch: {ns.shape} vs {self.obs_dim}"

        for i in range(n):
            self.s[self.idx] = s[i]
            self.a[self.idx] = a[i]
            self.r[self.idx] = r[i]
            self.ns[self.idx] = ns[i]
            self.d[self.idx] = d[i]

            self.idx += 1
            if self.idx >= self.capacity:
                self.idx = 0
                self.full = True

    def sample(self, batch_size):
        size = len(self)
        assert size > 0
        idxs = np.random.randint(0, size, size=(batch_size,))

        return (self.s[idxs],
                self.a[idxs],
                self.r[idxs],
                self.ns[idxs],
                self.d[idxs])
