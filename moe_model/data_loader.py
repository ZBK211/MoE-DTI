"""
DTI-MoE: 基于混合专家模型的药物-靶标亲和力预测
数据加载与预处理模块
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold


class DTIDataset(Dataset):
    """药物-靶标相互作用数据集

    加载预计算的药物和蛋白质嵌入特征，构建DTI对用于模型训练。
    """

    def __init__(self, pairs_df, drug_embeddings, protein_embeddings, protein_ids,
                 task='both'):
        """
        Args:
            pairs_df: DataFrame with columns ['drug-id', 'target-key', 'affinity', 'Label']
            drug_embeddings: dict mapping drug_id -> np.array (768,)
            protein_embeddings: dict mapping protein_id -> np.array (1536,)
            protein_ids: list of valid protein IDs
            task: 'regression', 'classification', 'both'
        """
        self.task = task
        self.drug_emb = drug_embeddings
        self.prot_emb = protein_embeddings

        # 只保留有embedding的pair
        valid_drugs = set(drug_embeddings.keys())
        valid_prots = set(protein_ids)

        mask = pairs_df['drug-id'].isin(valid_drugs) & pairs_df['target-key'].isin(valid_prots)
        self.pairs = pairs_df[mask].reset_index(drop=True)

        print(f"[DTIDataset] Loaded {len(self.pairs)}/{len(pairs_df)} pairs "
              f"({len(self.pairs) / len(pairs_df) * 100:.1f}% coverage)")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]
        drug_id = str(row['drug-id'])
        prot_id = str(row['target-key'])

        drug_feat = torch.FloatTensor(self.drug_emb[drug_id])
        prot_feat = torch.FloatTensor(self.prot_emb[prot_id])

        affinity = torch.FloatTensor([float(row['affinity'])])
        label = torch.FloatTensor([float(row['Label'])])

        return drug_feat, prot_feat, affinity, label


def load_embeddings(base_dir):
    """加载所有预计算的嵌入特征

    Returns:
        drug_embeddings: dict {drug_id: np.array(768,)}
        protein_embeddings: dict {protein_id: np.array(1536,)}
        protein_ids: list of protein IDs
    """
    # 加载药物分子嵌入 (768-dim)
    drug_npz = np.load(os.path.join(base_dir, 'smiles_embedding', 'mol_embeddings.npz'),
                       allow_pickle=True)
    drug_embeddings = {k: drug_npz[k].astype(np.float32) for k in drug_npz.files}
    print(
        f"[DataLoader] Loaded {len(drug_embeddings)} drug embeddings (dim={next(iter(drug_embeddings.values())).shape[0]})")

    # 加载蛋白质多模态融合嵌入 (1536-dim = 1280 ESM2 + 256 3D)
    prot_npz = np.load(os.path.join(base_dir, 'protein_embedding/outputs',
                                    'multimodal_protein_embeddings.npz'),
                       allow_pickle=True)
    protein_ids = list(prot_npz['protein_ids'])
    fused_features = prot_npz['fused']  # (229, 1536)
    protein_embeddings = {pid: fused_features[i].astype(np.float32)
                          for i, pid in enumerate(protein_ids)}
    print(f"[DataLoader] Loaded {len(protein_embeddings)} protein embeddings (dim={fused_features.shape[1]})")

    return drug_embeddings, protein_embeddings, protein_ids


def load_dataset(base_dir, dataset_name='KIBA', seed=42):
    """加载指定数据集

    Args:
        base_dir: 数据根目录
        dataset_name: 'KIBA' or 'DAVIS'
        seed: 随机种子

    Returns:
        pairs_df: DataFrame
    """
    csv_path = os.path.join(base_dir, 'data', f'{dataset_name}_processed.csv')
    df = pd.read_csv(csv_path)
    df['drug-id'] = df['drug-id'].astype(str)
    df['target-key'] = df['target-key'].astype(str)
    print(f"[DataLoader] Loaded {dataset_name}: {len(df)} pairs, "
          f"{df['drug-id'].nunique()} drugs, {df['target-key'].nunique()} targets")
    return df


def create_data_loaders(base_dir, dataset_name='KIBA', batch_size=256,
                        n_folds=5, fold_idx=0, seed=42, num_workers=0):
    """创建训练/验证/测试数据加载器 (5-Fold CV)

    使用5折交叉验证：
    - 4折用于训练
    - 当前折分为验证(50%)和测试(50%)
    """
    drug_emb, prot_emb, prot_ids = load_embeddings(base_dir)
    pairs_df = load_dataset(base_dir, dataset_name, seed)

    # K-Fold划分
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(kf.split(pairs_df))
    train_idx, test_val_idx = splits[fold_idx]

    # 将test_val进一步划分为验证和测试
    np.random.seed(seed)
    perm = np.random.permutation(len(test_val_idx))
    mid = len(perm) // 2
    val_idx = test_val_idx[perm[:mid]]
    test_idx = test_val_idx[perm[mid:]]

    train_df = pairs_df.iloc[train_idx]
    val_df = pairs_df.iloc[val_idx]
    test_df = pairs_df.iloc[test_idx]

    print(f"\n[DataLoader] Fold {fold_idx}: Train={len(train_df)}, "
          f"Val={len(val_df)}, Test={len(test_df)}")

    # 计算亲和力归一化参数 (仅基于训练集)
    affinity_mean = train_df['affinity'].mean()
    affinity_std = train_df['affinity'].std()

    train_dataset = DTIDataset(train_df, drug_emb, prot_emb, prot_ids)
    val_dataset = DTIDataset(val_df, drug_emb, prot_emb, prot_ids)
    test_dataset = DTIDataset(test_df, drug_emb, prot_emb, prot_ids)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers,
                             pin_memory=True)

    stats = {
        'affinity_mean': affinity_mean,
        'affinity_std': affinity_std,
        'drug_dim': 256,
        'protein_dim': 1536,
        'n_train': len(train_dataset),
        'n_val': len(val_dataset),
        'n_test': len(test_dataset),
    }

    return train_loader, val_loader, test_loader, stats
