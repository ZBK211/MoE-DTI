import torch
import torch.nn as nn


class NTXentLoss(nn.Module):
    def __init__(self, device, batch_size, temperature=0.1):
        super(NTXentLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = device
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        # 预先生成 Mask 避免在 forward 中重复生成
        self.mask_correlated_samples = self._get_correlated_mask().to(device)

    def _get_correlated_mask(self):
        N = 2 * self.batch_size
        mask = torch.ones((N, N), dtype=torch.bool).fill_diagonal_(0)
        for i in range(self.batch_size):
            mask[i, self.batch_size + i] = 0
            mask[self.batch_size + i, i] = 0
        return mask

    def forward(self, zis, zjs):
        batch_size = zis.shape[0]
        N = 2 * batch_size

        # Representations shape: (2N, C)
        representations = torch.cat([zis, zjs], dim=0)

        # Compute Cosine Similarity Matrix (2N x 2N)
        sim_matrix = torch.mm(representations, representations.t()) / self.temperature

        # 提取正样本 (对角线平移位置)
        sim_i_j = torch.diag(sim_matrix, batch_size)
        sim_j_i = torch.diag(sim_matrix, -batch_size)
        positives = torch.cat([sim_i_j, sim_j_i], dim=0).view(N, 1)

        # 根据 Mask 提取负样本
        negatives = sim_matrix[self.mask_correlated_samples].view(N, -1)

        # 拼接并计算损失
        logits = torch.cat((positives, negatives), dim=1)
        labels = torch.zeros(N, dtype=torch.long, device=self.device)

        loss = self.criterion(logits, labels) / N
        return loss