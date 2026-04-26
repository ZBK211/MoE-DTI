import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_scatter import scatter_add
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool

try:
    from .dataset_aug import NUM_ATOM_TYPE, NUM_CHIRALITY_TAG, NUM_BOND_TYPE, NUM_BOND_DIRECTION
except ImportError:
    # Fallback for direct script execution from repository root.
    from dataset_aug import NUM_ATOM_TYPE, NUM_CHIRALITY_TAG, NUM_BOND_TYPE, NUM_BOND_DIRECTION


def gcn_norm(edge_index, num_nodes=None):
    if num_nodes is None:
        num_nodes = edge_index.max().item() + 1 if edge_index.numel() > 0 else 0
    edge_weight = torch.ones((edge_index.size(1),), device=edge_index.device)
    row, col = edge_index[0], edge_index[1]
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


class GCNConvMolCLR(MessagePassing):
    def __init__(self, emb_dim, aggr="add"):
        super(GCNConvMolCLR, self).__init__(aggr=aggr)
        self.emb_dim = emb_dim

        self.weight = Parameter(torch.Tensor(emb_dim, emb_dim))
        self.bias = Parameter(torch.Tensor(emb_dim))

        # 边特征的 Embedding
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE, 1)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, 1)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = math.sqrt(6.0 / (self.weight.size(-2) + self.weight.size(-1)))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.size(0)
        # 为边增加自环
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)

        # 为自环增加特殊的属性标签
        self_loop_attr = torch.zeros(num_nodes, 2, device=edge_attr.device, dtype=edge_attr.dtype)
        self_loop_attr[:, 0] = NUM_BOND_TYPE - 1  # 最后一个索引给自环边
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)

        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        edge_index, _ = gcn_norm(edge_index, num_nodes)

        x = x @ self.weight
        out = self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

        if self.bias is not None:
            out += self.bias
        return out

    def message(self, x_j, edge_attr):
        return x_j if edge_attr is None else edge_attr + x_j


class GCNEncoder(nn.Module):
    def __init__(self, num_layer=5, emb_dim=300, feat_dim=256, out_dim=128, drop_ratio=0, pool='mean'):
        super(GCNEncoder, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio

        self.x_embedding1 = nn.Embedding(NUM_ATOM_TYPE, emb_dim)
        self.x_embedding2 = nn.Embedding(NUM_CHIRALITY_TAG, emb_dim)
        nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        nn.init.xavier_uniform_(self.x_embedding2.weight.data)

        self.gnns = nn.ModuleList([GCNConvMolCLR(emb_dim, aggr="add") for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])

        if pool == 'mean':
            self.pool = global_mean_pool
        elif pool == 'add':
            self.pool = global_add_pool
        elif pool == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError('Not defined pooling!')

        # 从 GCN 提取的表征维度投影到 feat_dim
        self.feat_lin = nn.Linear(emb_dim, feat_dim)

        # Projector (最终计算 Contrastive Loss 的头部)
        self.out_lin = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, out_dim)
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])

        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)

        h = self.pool(h, batch)
        r = self.feat_lin(h)  # Representation (可用于下游任务提取)
        z = self.out_lin(r)  # Projection (用于计算对比学习Loss)

        return r, z
