"""只看曝光日志，估算另一套推荐策略下的点击率。"""


def estimate(arm, click, logging, target):
    if ((logging == 0) & (target > 0)).any():
        raise ValueError("目标策略使用了没有曝光机会的频道，无法使用 IPS")
    weight = target[arm] / logging[arm]  # [n]
    clipped = weight.clamp(max=5)  # [n]
    return {
        "直接平均": click.mean(),
        "IPS": (weight * click).mean(),
        "自归一化 IPS": (weight * click).sum() / weight.sum(),
        "截断 IPS": (clipped * click).mean(),
    }
