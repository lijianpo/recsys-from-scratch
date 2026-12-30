"""用户级 A/B 分流和双侧两比例 z 检验。每人只有一次曝光。"""

import math

import torch


def experiment(n, control, treatment, seed):
    rng = torch.Generator().manual_seed(seed)
    group_b = torch.rand(n, generator=rng) < 0.5  # [n] 每位用户是否进入 B 组
    probability = torch.where(group_b, treatment, control)  # [n]
    click = torch.rand(n, generator=rng) < probability  # [n]
    return click[~group_b], click[group_b]  # [A 组人数]，[B 组人数]


def compare(a, b):
    """a、b 为两组的点击结果 [组人数]。输出 B 减 A 的绝对差、95% 置信区间和检验 p 值。"""
    na, nb = len(a), len(b)
    if min(na, nb) == 0:
        raise ValueError("两组都需要样本")
    pa, pb = a.double().mean().item(), b.double().mean().item()
    diff = pb - pa
    # 零假设下两组点击率相同，因此检验时合并估计方差。
    pooled = (pa * na + pb * nb) / (na + nb)
    se = math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    p = math.erfc(abs(diff) / (math.sqrt(2) * se)) if se else 1.0
    # 置信区间允许两组点击率不同，分别估计方差。
    radius = 1.96 * math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return diff, diff - radius, diff + radius, p


def sample_size(base, change):
    """双侧 5% 显著性水平、约 80% 检验功效，等量分组时每组的近似样本量。"""
    return math.ceil(2 * base * (1 - base) * (1.96 + 0.84) ** 2 / change**2)
