"""
DTI-MoE 多数据集联合训练 + 迁移学习

策略:
  - 共享: 模态编码器 + 跨模态注意力 + MoE层 + 分类头
  - 独立: 每个数据集一个回归头 (因为KIBA Score和pKd量纲不同)
  - 阶段1: 加载KIBA预训练权重初始化共享层
  - 阶段2: 在KIBA+DAVIS上联合训练，交替采样

这样一个模型就能同时在两个数据集上表现良好。
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .model import DTIMoE, DTIMoELoss, RMSNorm
from .data_loader import load_embeddings, load_dataset, DTIDataset
from .evaluate import evaluate, compute_metrics
from sklearn.model_selection import KFold


class DTIMoEMultiDataset(nn.Module):
    """支持多数据集的DTI-MoE模型
    
    共享底座 + 数据集特定的回归头
    """
    
    def __init__(self, base_model, dataset_names=('KIBA', 'DAVIS')):
        super().__init__()
        self.base = base_model
        self.dataset_names = dataset_names
        hidden_dim = base_model.hidden_dim
        
        # 为每个数据集创建独立回归头
        self.regression_heads = nn.ModuleDict()
        for name in dataset_names:
            self.regression_heads[name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1)
            )
        
        # 初始化新回归头
        for head in self.regression_heads.values():
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
    
    def forward(self, drug_feat, prot_feat, dataset_name='KIBA'):
        # 共享底座前向传播
        drug_h = self.base.drug_encoder(drug_feat)
        prot_h = self.base.prot_encoder(prot_feat)
        drug_cross, prot_cross = self.base.cross_attention(drug_h, prot_h)
        fused = torch.cat([drug_cross, prot_cross], dim=-1)
        
        total_aux_loss = 0.0
        h = fused
        for moe_layer in self.base.moe_layers:
            h, aux_loss = moe_layer(h)
            total_aux_loss += aux_loss
        
        # 数据集特定的回归头
        affinity_pred = self.regression_heads[dataset_name](h)
        # 共享分类头
        interaction_pred = self.base.classification_head(h)
        
        return affinity_pred, interaction_pred, total_aux_loss
    
    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}


class MultiDatasetLoss(nn.Module):
    """多数据集损失: 对每个数据集独立计算回归损失, 共享分类损失"""
    
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.01):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, aff_pred, int_pred, aff_true, lab_true, aux_loss):
        reg_loss = self.mse(aff_pred, aff_true)
        cls_loss = self.bce(int_pred, lab_true)
        total = self.alpha * reg_loss + self.beta * cls_loss + self.gamma * aux_loss
        return total, {
            'total': total.item(),
            'regression': reg_loss.item(),
            'classification': cls_loss.item(),
            'balance': aux_loss.item() if torch.is_tensor(aux_loss) else aux_loss,
        }


def create_fold_loaders(pairs_df, drug_emb, prot_emb, prot_ids,
                        batch_size=256, n_folds=5, fold_idx=0, seed=42):
    """为单个数据集创建 train/val/test loader"""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(kf.split(pairs_df))
    train_idx, test_val_idx = splits[fold_idx]
    
    np.random.seed(seed)
    perm = np.random.permutation(len(test_val_idx))
    mid = len(perm) // 2
    val_idx = test_val_idx[perm[:mid]]
    test_idx = test_val_idx[perm[mid:]]
    
    train_ds = DTIDataset(pairs_df.iloc[train_idx], drug_emb, prot_emb, prot_ids)
    val_ds = DTIDataset(pairs_df.iloc[val_idx], drug_emb, prot_emb, prot_ids)
    test_ds = DTIDataset(pairs_df.iloc[test_idx], drug_emb, prot_emb, prot_ids)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate_dataset(model, criterion, loader, device, dataset_name):
    """在指定数据集上评估"""
    model.eval()
    all_aff_t, all_aff_p, all_lab_t, all_lab_p = [], [], [], []
    total_loss, n = 0.0, 0
    
    for drug, prot, aff, lab in loader:
        drug, prot, aff, lab = drug.to(device), prot.to(device), aff.to(device), lab.to(device)
        aff_pred, int_pred, aux = model(drug, prot, dataset_name)
        loss, _ = criterion(aff_pred, int_pred, aff, lab, aux)
        total_loss += loss.item()
        n += 1
        all_aff_t.append(aff.cpu().numpy())
        all_aff_p.append(aff_pred.cpu().numpy())
        all_lab_t.append(lab.cpu().numpy())
        all_lab_p.append(int_pred.cpu().numpy())
    
    metrics = compute_metrics(
        np.concatenate(all_aff_t), np.concatenate(all_aff_p),
        np.concatenate(all_lab_t), np.concatenate(all_lab_p)
    )
    metrics['total_loss'] = total_loss / max(n, 1)
    return metrics


def train_joint():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(base_dir, 'data', 'KIBA_processed.csv')):
        base_dir = '.'
    
    # ---- 输出目录 ----
    timestamp = time.strftime('%b%d_%H-%M-%S')
    run_dir = os.path.join(base_dir, 'results', f'Joint_{timestamp}')
    os.makedirs(os.path.join(run_dir, 'checkpoints'), exist_ok=True)
    
    # ---- 加载数据 ----
    drug_emb, prot_emb, prot_ids = load_embeddings(base_dir)
    
    kiba_df = load_dataset(base_dir, 'KIBA')
    davis_df = load_dataset(base_dir, 'DAVIS')
    
    kiba_train, kiba_val, kiba_test = create_fold_loaders(
        kiba_df, drug_emb, prot_emb, prot_ids, batch_size=256)
    davis_train, davis_val, davis_test = create_fold_loaders(
        davis_df, drug_emb, prot_emb, prot_ids, batch_size=256)
    
    print(f"\nKIBA: train={len(kiba_train.dataset)}, val={len(kiba_val.dataset)}, test={len(kiba_test.dataset)}")
    print(f"DAVIS: train={len(davis_train.dataset)}, val={len(davis_val.dataset)}, test={len(davis_test.dataset)}")
    
    # ---- 构建模型 ----
    config = {
        'hidden_dim': 512, 'moe_hidden_dim': 1024, 'n_cross_attn_heads': 4,
        'num_shared_experts': 2, 'num_routed_experts': 8, 'top_k': 2,
        'num_moe_layers': 2, 'dropout': 0.1, 'noise_std': 0.1,
    }
    base_model = DTIMoE(drug_dim=256, prot_dim=1536, **config)
    
    # 加载KIBA预训练权重
    kiba_ckpt = os.path.join(base_dir, 'results', 'KIBA_Apr14_02-14-58/checkpoints', 'best_model.pth')
    if os.path.exists(kiba_ckpt):
        print(f"\n[Transfer] Loading KIBA pretrained weights...")
        ckpt = torch.load(kiba_ckpt, map_location='cpu', weights_only=False)
        base_model.load_state_dict(ckpt['model_state_dict'])
        print(f"[Transfer] KIBA weights loaded successfully!")
    else:
        print(f"[Warning] KIBA checkpoint not found, training from scratch")
    
    model = DTIMoEMultiDataset(base_model, dataset_names=['KIBA', 'DAVIS'])
    
    # 用预训练的KIBA回归头初始化KIBA的multi-dataset回归头
    model.regression_heads['KIBA'].load_state_dict(
        base_model.regression_head.state_dict())
    # DAVIS回归头用新的随机初始化（已在__init__中完成）
    
    model = model.to(device)
    params = model.count_parameters()
    print(f"[Model] Parameters: {params['trainable']:,}")
    
    criterion = MultiDatasetLoss(alpha=1.0, beta=0.5, gamma=0.01)
    
    # ---- 优化器: 共享层小学习率, 新头大学习率 ----
    shared_params = list(model.base.parameters())
    davis_head_params = list(model.regression_heads['DAVIS'].parameters())
    kiba_head_params = list(model.regression_heads['KIBA'].parameters())
    
    optimizer = optim.AdamW([
        {'params': shared_params, 'lr': 5e-5},          # 共享层: 小LR保护预训练知识
        {'params': kiba_head_params, 'lr': 1e-4},       # KIBA头: 中等LR微调
        {'params': davis_head_params, 'lr': 3e-4},      # DAVIS头: 大LR快速适应
    ], weight_decay=1e-4, betas=(0.9, 0.98))
    
    epochs = 60
    patience = 60
    best_combined = float('inf')
    patience_counter = 0
    history = {'kiba_val': [], 'davis_val': []}
    
    print(f"\n{'='*60}")
    print(f"Joint Training: KIBA + DAVIS | {epochs} epochs")
    print(f"Shared LR=5e-5 | KIBA Head LR=1e-4 | DAVIS Head LR=3e-4")
    print(f"{'='*60}\n")
    
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        
        kiba_iter = iter(kiba_train)
        davis_iter = iter(davis_train)
        
        epoch_loss = {'kiba_reg': 0, 'davis_reg': 0, 'cls': 0, 'n_kiba': 0, 'n_davis': 0}
        
        # 交替训练: 每步一个KIBA batch + 一个DAVIS batch
        max_steps = max(len(kiba_train), len(davis_train))
        
        for step in range(max_steps):
            # ---- KIBA step ----
            try:
                drug, prot, aff, lab = next(kiba_iter)
            except StopIteration:
                kiba_iter = iter(kiba_train)
                drug, prot, aff, lab = next(kiba_iter)
            
            drug, prot, aff, lab = drug.to(device), prot.to(device), aff.to(device), lab.to(device)
            optimizer.zero_grad()
            aff_p, int_p, aux = model(drug, prot, 'KIBA')
            loss_k, ld_k = criterion(aff_p, int_p, aff, lab, aux)
            loss_k.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss['kiba_reg'] += ld_k['regression']
            epoch_loss['cls'] += ld_k['classification']
            epoch_loss['n_kiba'] += 1
            
            # ---- DAVIS step ----
            try:
                drug, prot, aff, lab = next(davis_iter)
            except StopIteration:
                davis_iter = iter(davis_train)
                drug, prot, aff, lab = next(davis_iter)
            
            drug, prot, aff, lab = drug.to(device), prot.to(device), aff.to(device), lab.to(device)
            optimizer.zero_grad()
            aff_p, int_p, aux = model(drug, prot, 'DAVIS')
            loss_d, ld_d = criterion(aff_p, int_p, aff, lab, aux)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss['davis_reg'] += ld_d['regression']
            epoch_loss['n_davis'] += 1
        
        # ---- 验证 ----
        kiba_metrics = evaluate_dataset(model, criterion, kiba_val, device, 'KIBA')
        davis_metrics = evaluate_dataset(model, criterion, davis_val, device, 'DAVIS')
        
        history['kiba_val'].append(kiba_metrics)
        history['davis_val'].append(davis_metrics)
        
        elapsed = time.time() - t0
        nk, nd = max(epoch_loss['n_kiba'], 1), max(epoch_loss['n_davis'], 1)
        
        # 综合得分: 两个数据集MSE之和 (归一化后)
        combined_score = kiba_metrics['mse'] + davis_metrics['mse'] * 10  # DAVIS MSE较小，放大权重
        
        print(f"Epoch {epoch}/{epochs} ({elapsed:.0f}s)")
        print(f"  Train  KIBA Reg={epoch_loss['kiba_reg']/nk:.4f} | DAVIS Reg={epoch_loss['davis_reg']/nd:.4f}")
        print(f"  Val KIBA:  MSE={kiba_metrics['mse']:.4f} CI={kiba_metrics['ci']:.4f} AUC={kiba_metrics['auc']:.4f}")
        print(f"  Val DAVIS: MSE={davis_metrics['mse']:.4f} CI={davis_metrics['ci']:.4f} AUC={davis_metrics['auc']:.4f}")
        
        if combined_score < best_combined:
            best_combined = combined_score
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'config': config,
                'kiba_val': kiba_metrics,
                'davis_val': davis_metrics,
            }, os.path.join(run_dir, 'checkpoints', 'best_model.pth'))
            print(f"  ★ Best combined model saved! (score={combined_score:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[Early Stop] No improvement for {patience} epochs.")
                break
        print()
    
    # ---- 最终测试 ----
    print(f"\n{'='*60}")
    print("Loading best model for final test...")
    print(f"{'='*60}\n")
    
    best = torch.load(os.path.join(run_dir, 'checkpoints', 'best_model.pth'),
                      map_location=device, weights_only=False)
    model.load_state_dict(best['model_state_dict'])
    
    kiba_test_m = evaluate_dataset(model, criterion, kiba_test, device, 'KIBA')
    davis_test_m = evaluate_dataset(model, criterion, davis_test, device, 'DAVIS')
    
    print(f"{'='*60}")
    print(f"  联合模型 - KIBA 测试集结果")
    print(f"{'='*60}")
    print(f"  MSE:  {kiba_test_m['mse']:.4f}")
    print(f"  RMSE: {kiba_test_m['rmse']:.4f}")
    print(f"  CI:   {kiba_test_m['ci']:.4f}")
    print(f"  rm2:  {kiba_test_m['rm2']:.4f}")
    print(f"  AUC:  {kiba_test_m['auc']:.4f}")
    print(f"  AUPR: {kiba_test_m['aupr']:.4f}")
    print(f"  F1:   {kiba_test_m['f1']:.4f}")
    
    print(f"\n{'='*60}")
    print(f"  联合模型 - DAVIS 测试集结果")
    print(f"{'='*60}")
    print(f"  MSE:  {davis_test_m['mse']:.4f}")
    print(f"  RMSE: {davis_test_m['rmse']:.4f}")
    print(f"  CI:   {davis_test_m['ci']:.4f}")
    print(f"  rm2:  {davis_test_m['rm2']:.4f}")
    print(f"  AUC:  {davis_test_m['auc']:.4f}")
    print(f"  AUPR: {davis_test_m['aupr']:.4f}")
    print(f"  F1:   {davis_test_m['f1']:.4f}")
    
    # 保存结果
    def to_native(obj):
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, dict): return {k: to_native(v) for k, v in obj.items()}
        if isinstance(obj, list): return [to_native(i) for i in obj]
        return obj
    
    results = {'kiba_test': to_native(kiba_test_m), 'davis_test': to_native(davis_test_m)}
    with open(os.path.join(run_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(run_dir, 'history.json'), 'w') as f:
        json.dump(to_native(history), f, indent=2)
    
    print(f"\nAll results saved to {run_dir}")


if __name__ == '__main__':
    train_joint()
