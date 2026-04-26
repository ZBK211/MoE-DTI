import os
import pandas as pd
import numpy as np
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

try:
    from .dataset_aug import MoleculeDatasetMix
    from .gcnencoder import GCNEncoder
    from .loss import NTXentLoss
except ImportError:
    from dataset_aug import MoleculeDatasetMix
    from gcnencoder import GCNEncoder
    from loss import NTXentLoss


class MolCLR:
    def __init__(self, csv_path, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")

        # 日志记录
        log_dir = os.path.join('ckpt_molclr', datetime.now().strftime('%b%d_%H-%M-%S'))
        self.writer = SummaryWriter(log_dir=log_dir)
        self.model_dir = os.path.join(log_dir, 'checkpoints')
        os.makedirs(self.model_dir, exist_ok=True)

        # 数据与损失函数初始化
        dataset = MoleculeDatasetMix(csv_path, is_train=True)
        self.train_loader = DataLoader(
            dataset, batch_size=config['batch_size'],
            shuffle=True, drop_last=True, num_workers=0
        )
        self.nt_xent_criterion = NTXentLoss(self.device, config['batch_size'], config['temperature'])

    def _init_model(self):
        """统一初始化模型结构"""
        return GCNEncoder(
            num_layer=self.config['num_layer'],
            emb_dim=self.config['emb_dim'],
            feat_dim=self.config['feat_dim'],
            out_dim=self.config['out_dim']
        ).to(self.device)

    def train(self):
        # 初始化我们重构的 GCNEncoder
        model = GCNEncoder(
            num_layer=self.config['num_layer'],
            emb_dim=self.config['emb_dim'],
            feat_dim=self.config['feat_dim'],
            out_dim=self.config['out_dim']
        ).to(self.device)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.config['learning_rate'], weight_decay=self.config['weight_decay']
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=self.config['epochs'], eta_min=1e-5)

        n_iter = 0
        for epoch in range(self.config['epochs']):
            model.train()
            epoch_loss = 0.0

            for bn, (data_i, data_j) in enumerate(self.train_loader):
                data_i, data_j = data_i.to(self.device), data_j.to(self.device)
                optimizer.zero_grad()

                # 前向传播 (返回 representation 和 projection)
                _, zis = model(data_i)
                _, zjs = model(data_j)

                # 特征 L2 归一化后进入 NT-Xent
                loss = self.nt_xent_criterion(F.normalize(zis, dim=1), F.normalize(zjs, dim=1))

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

                if n_iter % 10 == 0:
                    self.writer.add_scalar('Loss/train', loss.item(), n_iter)
                    self.writer.add_scalar('LR', scheduler.get_last_lr()[0], n_iter)
                n_iter += 1

            scheduler.step()
            avg_loss = epoch_loss / len(self.train_loader)
            print(
                f"Epoch [{epoch + 1:03d}/{self.config['epochs']}] | Avg Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

            if (epoch + 1) % self.config['save_every_n_epochs'] == 0:
                torch.save(model.state_dict(), os.path.join(self.model_dir, f'model_epoch_{epoch + 1}.pth'))

        torch.save(model.state_dict(), os.path.join(self.model_dir, 'model_final.pth'))
        print("Training completed! Model weights saved.")
        return model

    def load_and_extract(self, pth_path, csv_path, save_path="mol_embeddings.npz"):
        """【新增方法】直接加载权重并提取表征"""
        print(f"\n--- 正在从 {pth_path} 加载权重 ---")

        # 1. 初始化模型
        model = self._init_model()

        # 2. 加载权重
        state_dict = torch.load(pth_path, map_location=self.device)
        model.load_state_dict(state_dict)

        # 3. 调用现有的提取方法
        self.extract_embeddings(model, csv_path, save_path)

    def extract_embeddings(self, model, csv_path, save_path="mol_embeddings.npz"):
        print("\n--- 开始提取分子表征 (Embeddings) ---")
        dataset = MoleculeDatasetMix(csv_path, is_train=False)
        loader = DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False, drop_last=False,
                            num_workers=0)

        # --- 关键：读取 ID 列表 ---
        df = pd.read_csv(csv_path)
        drug_ids = df['pdbid'].astype(str).tolist()  # 确保这里的列名 'drug-id' 与你 CSV 一致

        model.eval()
        embeddings_list = []
        with torch.no_grad():
            for data in loader:
                r, _ = model(data.to(self.device))
                embeddings_list.append(r.cpu().numpy())

        embeddings = np.concatenate(embeddings_list, axis=0)

        # --- 关键修改：构建 ID -> Embedding 的映射字典 ---
        # 这样 npz 里的键就是 'CHEMBL123'，值就是对应的向量
        embedding_dict = {d_id: emb for d_id, emb in zip(drug_ids, embeddings)}

        # 使用 ** 解包字典保存
        np.savez_compressed(save_path, **embedding_dict)

        print(f"成功提取 {len(embedding_dict)} 个分子的表征")
        print(f"已保存至: {os.path.abspath(save_path)}")


if __name__ == "__main__":
    # 配置字典 (参数与 GCN 参数与训练循环对齐)
    config = {
        'batch_size': 256,
        'epochs': 150,
        'learning_rate': 3e-4,
        'weight_decay': 1e-5,
        'temperature': 0.1,
        'num_layer': 5,
        'emb_dim': 300,
        'feat_dim': 256,
        'out_dim': 128,
        'save_every_n_epochs': 20
    }

    csv_file_path = "../data/id_smile.csv"
    output_npz_path = "mol_embeddings.npz"

    MODE = 'extract'  # 场景2：直接调用 .pth 提取

    engine = MolCLR(csv_file_path, config)

    if MODE == 'train':
        trained_model = engine.train()
        engine.extract_embeddings(trained_model, csv_file_path, save_path = output_npz_path)

    elif MODE == 'extract':
        # 替换为你实际的 .pth 文件路径
        PTH_FILE = "ckpt_molclr/Apr14_00-32-47/checkpoints/model_final.pth"
        engine.load_and_extract(PTH_FILE, csv_file_path, save_path = output_npz_path)
