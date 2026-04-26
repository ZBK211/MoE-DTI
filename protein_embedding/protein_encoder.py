import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool, global_max_pool


def rbf(dist, d_min=0.0, d_max=20.0, num_rbfs=16):
    """
    将距离做 RBF 编码

    Args:
        dist: [E]
        d_min: 最小距离
        d_max: 最大距离
        num_rbfs: RBF 基数量

    Returns:
        [E, num_rbfs]
    """
    device = dist.device
    centers = torch.linspace(d_min, d_max, num_rbfs, device=device)
    width = (d_max - d_min) / num_rbfs
    dist = dist.unsqueeze(-1)  # [E, 1]
    return torch.exp(-((dist - centers) ** 2) / (width ** 2 + 1e-8))


class ResidueGeomLayer(nn.Module):
    """
    残基级几何图层：
    - 一条分支处理序列边 edge_index_seq
    - 一条分支处理空间边 edge_index_spatial
    - 空间边利用距离的 RBF 编码进行门控
    """

    def __init__(self, hidden_dim: int, num_rbfs: int = 16, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_rbfs = num_rbfs

        # 序列边消息变换
        self.seq_msg = nn.Linear(hidden_dim, hidden_dim)

        # 空间边距离编码 -> hidden_dim
        self.spatial_rbf_proj = nn.Sequential(
            nn.Linear(num_rbfs, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 空间边节点消息变换
        self.spatial_msg = nn.Linear(hidden_dim, hidden_dim)

        # 节点更新
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def aggregate_sum(self, messages, dst_index, num_nodes):
        """
        按目标节点聚合消息

        Args:
            messages: [E, hidden_dim]
            dst_index: [E]
            num_nodes: N

        Returns:
            [N, hidden_dim]
        """
        out = torch.zeros(
            num_nodes,
            messages.size(-1),
            device=messages.device,
            dtype=messages.dtype
        )
        out.index_add_(0, dst_index, messages)
        return out

    def forward(self, x, pos, edge_index_seq, edge_index_spatial):
        """
        Args:
            x: [N, hidden_dim]
            pos: [N, 3]
            edge_index_seq: [2, E_seq]
            edge_index_spatial: [2, E_spatial]

        Returns:
            out: [N, hidden_dim]
        """
        num_nodes = x.size(0)

        # ===== 1. 序列边分支 =====
        if edge_index_seq is not None and edge_index_seq.numel() > 0:
            src_seq, dst_seq = edge_index_seq  # [E_seq], [E_seq]
            seq_messages = self.seq_msg(x[src_seq])   # [E_seq, hidden_dim]
            seq_out = self.aggregate_sum(seq_messages, dst_seq, num_nodes)
        else:
            seq_out = torch.zeros_like(x)

        # ===== 2. 空间边分支 =====
        if edge_index_spatial is not None and edge_index_spatial.numel() > 0:
            src_sp, dst_sp = edge_index_spatial  # [E_sp], [E_sp]

            # 距离
            dist = torch.norm(pos[src_sp] - pos[dst_sp], dim=-1)  # [E_sp]

            # RBF 编码
            edge_attr_spatial = rbf(
                dist,
                d_min=0.0,
                d_max=20.0,
                num_rbfs=self.num_rbfs
            )  # [E_sp, num_rbfs]

            # 距离门控向量
            radial = self.spatial_rbf_proj(edge_attr_spatial)  # [E_sp, hidden_dim]

            # 节点消息 × 距离门控
            spatial_messages = self.spatial_msg(x[src_sp]) * radial  # [E_sp, hidden_dim]

            # 聚合到目标节点
            spatial_out = self.aggregate_sum(spatial_messages, dst_sp, num_nodes)
        else:
            spatial_out = torch.zeros_like(x)

        # ===== 3. 融合更新 =====
        out = self.update_mlp(torch.cat([x, seq_out, spatial_out], dim=-1))
        out = self.norm(x + out)  # 残差连接
        return out


class AttentionReadout(nn.Module):
    """
    简单注意力池化，将节点表示汇聚成图表示
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, batch):
        """
        Args:
            x: [num_nodes, hidden_dim]
            batch: [num_nodes]

        Returns:
            [batch_size, hidden_dim]
        """
        scores = self.gate(x)  # [num_nodes, 1]

        unique_batches = batch.unique(sorted=True)
        out = []

        for b in unique_batches:
            mask = (batch == b)
            x_b = x[mask]         # [n_b, hidden_dim]
            s_b = scores[mask]    # [n_b, 1]
            a_b = torch.softmax(s_b, dim=0)
            g_b = torch.sum(a_b * x_b, dim=0)  # [hidden_dim]
            out.append(g_b)

        return torch.stack(out, dim=0)  # [batch_size, hidden_dim]


class ProteinEncoder(nn.Module):
    """
    蛋白编码器输出三类表征：
    - Z_p: 残基级表示 [num_nodes, hidden_dim]
    - g_p: 蛋白级全局表示 [batch_size, hidden_dim]
    - s_p: 对比学习投影表示 [batch_size, proj_dim]
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        proj_dim: int = 128,
        num_layers: int = 3,
        num_rbfs: int = 16,
        dropout: float = 0.1
    ):
        super().__init__()

        # 输入映射
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 多层几何图层
        self.layers = nn.ModuleList([
            ResidueGeomLayer(
                hidden_dim=hidden_dim,
                num_rbfs=num_rbfs,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # 图级池化
        self.readout = AttentionReadout(hidden_dim)

        # 融合 attn / mean / max 三种图表示
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 对比学习投影头
        self.contrast_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, proj_dim)
        )

    def forward(self, data):
        """
        Args:
            data.x: [num_nodes, in_dim]
            data.pos: [num_nodes, 3]
            data.edge_index_seq: [2, E_seq]
            data.edge_index_spatial: [2, E_spatial]
            data.batch: [num_nodes] (如果没有，默认单图)

        Returns:
            dict with:
                Z_p: [num_nodes, hidden_dim]
                g_p: [batch_size, hidden_dim]
                s_p: [batch_size, proj_dim]
        """
        x = data.x
        pos = data.pos
        edge_index_seq = data.edge_index_seq
        edge_index_spatial = data.edge_index_spatial

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # 输入映射
        h = self.input_proj(x)

        # 多层编码
        for layer in self.layers:
            h = layer(h, pos, edge_index_seq, edge_index_spatial)

        # 残基级表示
        Z_p = h

        # 图级表示
        g_attn = self.readout(Z_p, batch)
        g_mean = global_mean_pool(Z_p, batch)
        g_max = global_max_pool(Z_p, batch)

        g_p = self.global_proj(torch.cat([g_attn, g_mean, g_max], dim=-1))

        # 对比学习投影表示
        s_p = self.contrast_proj(g_p)

        return {
            "Z_p": Z_p,
            "g_p": g_p,
            "s_p": s_p
        }