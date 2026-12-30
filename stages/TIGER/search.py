"""前缀树约束的束搜索。只扩展电影目录中确实存在的编号。"""

import torch


def build_trie(codes):
    """每层一张表 [当前节点, 下一个码字] → 下一层节点。最后一层直接存电影行号。"""
    vocab = int(codes.max()) + 1
    node = torch.zeros(len(codes), dtype=torch.long)  # [电影数]
    tables = []
    for level in range(codes.size(1)):
        table = torch.full((int(node.max()) + 1, vocab), -1)  # [本层节点数, 词表大小]
        if level == codes.size(1) - 1:
            child = torch.arange(len(codes))  # [电影数]
        else:
            _, child = codes[:, : level + 1].unique(dim=0, return_inverse=True)
        table[node, codes[:, level]] = child
        tables.append(table)
        node = child
    return tables


@torch.no_grad()
def generate(model, tables, history, seen, k=10, width=32):
    """每步保留最多 width 条最可能的路径，最后返回 k 部电影。"""
    if width < k:
        raise ValueError("束宽不能小于返回条数")
    memory, pad = model.encode(history)
    batch = len(history)
    prefix = torch.empty(batch, 1, 0, dtype=torch.long)  # [B, 束宽, 已生成码字数]
    node = torch.zeros(batch, 1, dtype=torch.long)  # [B, 束宽]
    score = torch.zeros(batch, 1)  # [B, 束宽]
    for level, table in enumerate(tables):
        beams = node.size(1)
        logits = model.decode(
            memory.repeat_interleave(beams, 0),
            pad.repeat_interleave(beams, 0),
            prefix.flatten(0, 1),
        )
        next_logp = logits[:, -1].log_softmax(-1).reshape(batch, beams, model.vocab)

        child = table[node]  # [B, 束宽, 词表大小]，-1 表示没有这种编码
        allowed = child >= 0
        if level == len(tables) - 1:
            watched = seen.gather(1, child.clamp(min=0).flatten(1)).reshape_as(child)
            allowed &= ~watched
        total = (score[:, :, None] + next_logp).masked_fill(~allowed, -torch.inf)
        options = total.flatten(1)  # [B, 束宽 × 词表大小]
        score, choice = options.topk(min(width, options.size(1)))  # [B, 新束宽]，[B, 新束宽]
        # 对一维下标做整除和取余，分别得到父路径和新码字。
        parent = choice // model.vocab  # [B, 新束宽]
        token = choice % model.vocab  # [B, 新束宽]
        previous = prefix.gather(1, parent[:, :, None].expand(-1, -1, level))  # [B, 新束宽, level]
        prefix = torch.cat([previous, token[:, :, None]], dim=2)  # [B, 新束宽, level + 1]
        node = child.flatten(1).gather(1, choice).clamp(min=0)  # [B, 新束宽]
    return node[:, :k].masked_fill(~score[:, :k].isfinite(), -1)  # [B, k]
