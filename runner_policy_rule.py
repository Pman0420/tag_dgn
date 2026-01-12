import torch

def runner_policy_rule(env, p_best=0.75, p_random=0.10):
    """
    p_best:   最良手（距離最大）を選ぶ確率
    p_random: 完全ランダムを選ぶ確率
    残り:     上位K手からランダム（=強すぎを抑える）
    """
    device = env.chaser.device
    N = env.runner.shape[0]
    size = env.size

    # action: 0 up(x-1), 1 down(x+1), 2 left(y-1), 3 right(y+1), 4 stay
    moves = torch.tensor([[-1,0],[+1,0],[0,-1],[0,+1],[0,0]], device=device)  # (5,2)

    r = env.runner  # (N,2)
    c = env.chaser  # (N,2)

    # 次位置候補 (N,5,2)
    cand = r[:, None, :] + moves[None, :, :]

    # 盤内判定
    valid = (cand[...,0] >= 0) & (cand[...,0] < size) & (cand[...,1] >= 0) & (cand[...,1] < size)

    # 距離（マンハッタン） (N,5)
    dist = (cand[...,0] - c[:,None,0]).abs() + (cand[...,1] - c[:,None,1]).abs()

    # invalid は極小に落とす
    dist = torch.where(valid, dist, torch.full_like(dist, -10_000))

    # 上位K手から選ぶ（強すぎを抑える）
    K = 3
    topv, topi = torch.topk(dist, k=K, dim=1)      # (N,K)
    # “上位K”内を一様にランダム
    pick_k = torch.randint(0, K, (N,), device=device)
    act_topk = topi[torch.arange(N, device=device), pick_k]

    # 最良手
    act_best = topi[:,0]

    # 完全ランダム（ただし valid 内）
    # validな行動が1つも無いことは通常ないが、念のため
    rand_act = torch.randint(0, 5, (N,), device=device)
    # invalid引いた場合は stay に寄せる
    rand_act = torch.where(valid[torch.arange(N, device=device), rand_act], rand_act, torch.full_like(rand_act, 4))

    u = torch.rand((N,), device=device)
    act = torch.where(u < p_random, rand_act,
          torch.where(u < p_random + p_best, act_best, act_topk))
    return act.long()
