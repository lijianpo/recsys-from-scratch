r"""第 2 步:定义 TDM(Tree-based Deep Model)召回模型。

双塔的限制:用户和电影只能在最后做点积,否则无法快速检索。
TDM 换了一个思路:把所有电影放在一棵二叉树的叶子上,像查目录一样从上往下找:

               根
            /      \
        节点 1     节点 2          每一层只保留分数最高的若干个节点,
        /   \     /   \         再看它们的孩子,一直走到叶子
      ...   ...  ...   ...
     电影  电影  电影  电影

每一步只给少量节点打分,所以打分的网络可以很复杂,不再局限于点积。
电影有 N 部时,只需要走 log2(N) 层。

节点编号:根是 0,节点 n 的两个孩子是 2n+1 和 2n+2。
"""
import torch
import torch.nn as nn

DEPTH = 12  # 树的层数。2 的 12 次方 = 4096,放得下 3883 部电影


def build_tree(vectors):
    """建树:相似的电影放在一起。返回每部电影所在的叶子节点编号 [电影数 + 1],编号 0 是填充。

    做法:沿着差异最大的方向,把电影平均分成两半,再对每一半重复,直到每组只剩一部。
    vectors:电影向量 [电影数 + 1, D]
    """
    leaf = torch.zeros(len(vectors), dtype=torch.long)

    def split(movies, node, level):
        if len(movies) == 0:
            return
        if level == DEPTH:
            leaf[movies] = node
            return
        x = vectors[movies] - vectors[movies].mean(dim=0)
        direction = torch.linalg.svd(x, full_matrices=False).Vh[0]  # 差异最大的方向 [D]
        order = (x @ direction).argsort()
        half = (len(movies) + 1) // 2
        split(movies[order[:half]], 2 * node + 1, level + 1)
        split(movies[order[half:]], 2 * node + 2, level + 1)

    split(torch.arange(1, len(vectors)), node=0, level=0)
    return leaf


def ancestor(leaf, level):
    """叶子节点在第 level 层的祖先。节点编号加 1 后,每往上一层就是除以 2。"""
    return ((leaf + 1) >> (DEPTH - level)) - 1


class TDM(nn.Module):
    def __init__(self, num_movies, dim=64, num_windows=5):
        super().__init__()
        self.num_windows = num_windows
        self.register_buffer("leaf", torch.zeros(num_movies + 1, dtype=torch.long))  # 每部电影的叶子节点
        self.node_table = nn.Embedding(2 ** (DEPTH + 1) - 1, dim)   # 树上每个节点一个向量
        nn.init.normal_(self.node_table.weight, std=0.02)
        self.user_layer = nn.Linear(num_windows * dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim * 3, 128), nn.ReLU(), nn.Linear(128, 1))

    def user_vector(self, history):
        """历史 50 部按时间分成 5 段,每段取平均,再拼接。返回 [B, D]。"""
        mask = (history > 0).unsqueeze(2).float()                   # [B, 50, 1]
        x = self.node_table(self.leaf[history]) * mask              # 历史电影用叶子节点的向量 [B, 50, D]
        x = x.view(len(x), self.num_windows, -1, x.shape[2]).sum(dim=2)            # [B, 5, D]
        count = mask.view(len(x), self.num_windows, -1).sum(dim=2, keepdim=True)   # 每段有几部 [B, 5, 1]
        return self.user_layer((x / count.clamp(min=1)).flatten(1))                # [B, D]

    def forward(self, user_vec, nodes):
        """给节点打分。user_vec:[B, D];nodes:[B, N]。返回 [B, N],还没有做 sigmoid。"""
        n = self.node_table(nodes)                                  # [B, N, D]
        u = user_vec.unsqueeze(1).expand_as(n)                      # [B, N, D]
        return self.mlp(torch.cat([u, n, u * n], dim=2)).squeeze(2)
