import copy
import torch
import torch.nn.functional as F


def drop_edges(edge_index, drop_prob=0.1):
    """
    随机丢弃一部分边
    edge_index: [2, E]
    """
    if edge_index is None or edge_index.numel() == 0:
        return edge_index

    num_edges = edge_index.size(1)
    keep_mask = torch.rand(num_edges, device=edge_index.device) > drop_prob

    if keep_mask.sum() == 0:
        rand_idx = torch.randint(0, num_edges, (1,), device=edge_index.device)
        keep_mask[rand_idx] = True

    return edge_index[:, keep_mask]


def mask_node_features(x, mask_prob=0.10):
    """
    随机 mask 一部分节点特征
    x: [N, F]
    """
    x = x.clone()
    num_nodes = x.size(0)
    mask = torch.rand(num_nodes, device=x.device) < mask_prob
    x[mask] = 0.0
    return x


def perturb_positions(pos, noise_std=0.02):
    """
    给坐标加轻微高斯噪声
    pos: [N, 3]
    """
    pos = pos.clone()
    noise = torch.randn_like(pos) * noise_std
    return pos + noise


def augment_protein_graph(
    data,
    feat_mask_prob=0.10,
    edge_drop_prob=0.10,
    pos_noise_std=0.02
):
    """
    构造一个增强视图
    """
    aug_data = copy.deepcopy(data)

    aug_data.x = mask_node_features(aug_data.x, feat_mask_prob)

    if hasattr(aug_data, "edge_index_seq") and aug_data.edge_index_seq is not None:
        # 序列边尽量少 drop
        aug_data.edge_index_seq = drop_edges(aug_data.edge_index_seq, drop_prob=0.02)

    if hasattr(aug_data, "edge_index_spatial") and aug_data.edge_index_spatial is not None:
        aug_data.edge_index_spatial = drop_edges(
            aug_data.edge_index_spatial,
            drop_prob=edge_drop_prob
        )

    if hasattr(aug_data, "pos") and aug_data.pos is not None:
        aug_data.pos = perturb_positions(aug_data.pos, noise_std=pos_noise_std)

    return aug_data


def info_nce_loss(z1, z2, temperature=0.2):
    """
    SimCLR/NT-Xent 风格 InfoNCE
    z1: [B, D]
    z2: [B, D]
    """
    batch_size = z1.size(0)

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    z = torch.cat([z1, z2], dim=0)   # [2B, D]
    sim = torch.matmul(z, z.t())     # [2B, 2B]
    sim = sim / temperature

    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)

    targets = torch.arange(batch_size, device=z.device)
    targets = torch.cat([targets + batch_size, targets], dim=0)

    loss = F.cross_entropy(sim, targets)
    return loss