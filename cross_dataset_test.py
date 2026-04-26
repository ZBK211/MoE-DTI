"""跨数据集泛化评估: 用KIBA训练的模型预测DAVIS"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_model.model import build_model
from moe_model.data_loader import load_embeddings, load_dataset, DTIDataset
from moe_model.evaluate import evaluate, compute_metrics
from torch.utils.data import DataLoader


def cross_dataset_test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = '.'
    ckpt_path = 'results/KIBA_Apr14_02-14-58/checkpoints/best_model.pth'

    # 加载嵌入
    drug_emb, prot_emb, prot_ids = load_embeddings(base_dir)

    # 加载DAVIS数据集（全部作为测试集）
    davis_df = load_dataset(base_dir, 'DAVIS')

    # 构建dataset
    davis_dataset = DTIDataset(davis_df, drug_emb, prot_emb, prot_ids)
    davis_loader = DataLoader(davis_dataset, batch_size=256, shuffle=False, pin_memory=True)

    # 加载KIBA训练的模型
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, criterion = build_model(
        drug_dim=256, prot_dim=1536,
        config=ckpt.get('config', {})
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    # 收集预测结果
    all_aff_true, all_aff_pred = [], []
    all_lab_true, all_lab_pred = [], []

    with torch.no_grad():
        for drug_feat, prot_feat, affinity, label in davis_loader:
            drug_feat = drug_feat.to(device)
            prot_feat = prot_feat.to(device)
            aff_pred, int_pred, _ = model(drug_feat, prot_feat)
            all_aff_true.append(affinity.numpy())
            all_aff_pred.append(aff_pred.cpu().numpy())
            all_lab_true.append(label.numpy())
            all_lab_pred.append(int_pred.cpu().numpy())

    all_aff_true = np.concatenate(all_aff_true)
    all_aff_pred = np.concatenate(all_aff_pred)
    all_lab_true = np.concatenate(all_lab_true)
    all_lab_pred = np.concatenate(all_lab_pred)

    metrics = compute_metrics(all_aff_true, all_aff_pred, all_lab_true, all_lab_pred)

    print(f"\n{'='*60}")
    print(f"跨数据集泛化评估: KIBA模型 → DAVIS测试")
    print(f"DAVIS可用样本: {len(davis_dataset)} / {len(davis_df)}")
    print(f"{'='*60}")
    print(f"\n【排序指标 - 最有参考价值】")
    print(f"  CI (Concordance Index): {metrics['ci']:.4f}")
    print(f"  Spearman r:             {metrics['spearman_r']:.4f}")
    print(f"  Pearson r:              {metrics['pearson_r']:.4f}")
    print(f"\n【分类指标 - 有参考价值】")
    print(f"  AUC-ROC:    {metrics['auc']:.4f}")
    print(f"  AUPR:       {metrics['aupr']:.4f}")
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  F1:         {metrics['f1']:.4f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"\n【回归指标 - 仅供参考，量纲不同】")
    print(f"  MSE:        {metrics['mse']:.4f}  (KIBA Score vs pKd, 不可直接比较)")
    print(f"  RMSE:       {metrics['rmse']:.4f}")
    print(f"  R²:         {metrics['r2']:.4f}")


if __name__ == '__main__':
    cross_dataset_test()
