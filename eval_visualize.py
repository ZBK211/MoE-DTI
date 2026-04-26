"""
DTI-MoE 完整评估与可视化脚本

对联合训练模型在KIBA和DAVIS两个数据集上进行评估，
并生成全部可视化图表。
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_model.model import DTIMoE, DTIMoELoss
from moe_model.train_joint import DTIMoEMultiDataset, MultiDatasetLoss, create_fold_loaders
from moe_model.data_loader import load_embeddings, load_dataset, DTIDataset
from moe_model.evaluate import compute_metrics

plt.rcParams['figure.dpi'] = 200
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['font.size'] = 11

BASE_DIR = '.'
OUTPUT_DIR = os.path.join(BASE_DIR, 'figures')
JOINT_CKPT = os.path.join(BASE_DIR, 'results', 'Joint_Apr14_09-12-12/checkpoints', 'best_model.pth')
KIBA_HISTORY = os.path.join(BASE_DIR, 'results', 'KIBA_Apr14_02-14-58', 'history.json')
JOINT_HISTORY = os.path.join(BASE_DIR, 'results', 'Joint_Apr14_09-12-12', 'history.json')

DATASETS = ['KIBA', 'DAVIS']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# 1. 加载模型 & 数据
# ============================================================

def load_joint_model():
    """加载联合训练模型"""
    config = {
        'hidden_dim': 512, 'moe_hidden_dim': 1024, 'n_cross_attn_heads': 4,
        'num_shared_experts': 2, 'num_routed_experts': 8, 'top_k': 2,
        'num_moe_layers': 2, 'dropout': 0.1, 'noise_std': 0.1,
    }
    base_model = DTIMoE(drug_dim=256, prot_dim=1536, **config)
    model = DTIMoEMultiDataset(base_model, dataset_names=['KIBA', 'DAVIS'])

    ckpt = torch.load(JOINT_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    print(f"[Model] Loaded joint model from {JOINT_CKPT}")
    return model


def load_data():
    """加载所有数据集"""
    drug_emb, prot_emb, prot_ids = load_embeddings(BASE_DIR)

    loaders = {}
    for ds in DATASETS:
        df = load_dataset(BASE_DIR, ds)
        _, _, test_loader = create_fold_loaders(
            df, drug_emb, prot_emb, prot_ids, batch_size=256, fold_idx=0)
        loaders[ds] = test_loader
    return loaders


# ============================================================
# 2. 评估
# ============================================================

@torch.no_grad()
def full_evaluate(model, loaders):
    """在两个数据集上完整评估，返回 metrics 和原始预测值"""
    criterion = MultiDatasetLoss()
    results = {}

    for ds_name, loader in loaders.items():
        all_aff_t, all_aff_p, all_lab_t, all_lab_p = [], [], [], []

        for drug, prot, aff, lab in loader:
            drug, prot, aff, lab = (drug.to(DEVICE), prot.to(DEVICE),
                                     aff.to(DEVICE), lab.to(DEVICE))
            aff_pred, int_pred, aux = model(drug, prot, ds_name)
            all_aff_t.append(aff.cpu().numpy())
            all_aff_p.append(aff_pred.cpu().numpy())
            all_lab_t.append(lab.cpu().numpy())
            all_lab_p.append(int_pred.cpu().numpy())

        aff_t = np.concatenate(all_aff_t).flatten()
        aff_p = np.concatenate(all_aff_p).flatten()
        lab_t = np.concatenate(all_lab_t).flatten()
        lab_p = np.concatenate(all_lab_p).flatten()

        metrics = compute_metrics(aff_t, aff_p, lab_t, lab_p)
        results[ds_name] = {
            'metrics': metrics,
            'aff_true': aff_t, 'aff_pred': aff_p,
            'lab_true': lab_t, 'lab_pred_logits': lab_p,
            'lab_pred_prob': 1 / (1 + np.exp(-lab_p)),
        }

        print(f"\n{'='*55}")
        print(f"  [{ds_name}] Test Results")
        print(f"{'='*55}")
        for k, v in metrics.items():
            print(f"  {k:>15s}: {v:.4f}")

    return results


# ============================================================
# 3. 可视化函数
# ============================================================

def viz_training_curves_kiba(save_path):
    """KIBA 单独训练曲线"""
    if not os.path.exists(KIBA_HISTORY):
        print(f"[Skip] KIBA history not found")
        return
    with open(KIBA_HISTORY) as f:
        history = json.load(f)

    train_data = history['train']
    val_data = history['val']
    epochs = range(1, len(train_data) + 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('KIBA Single-Dataset Training Curves', fontsize=14, fontweight='bold')

    ax = axes[0, 0]
    ax.plot(epochs, [d['total'] for d in train_data], 'b-', label='Train', alpha=0.8)
    ax.plot(epochs, [d['total_loss'] for d in val_data], 'r-', label='Val', alpha=0.8)
    ax.set_title('Total Loss'); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(epochs, [d['regression'] for d in train_data], 'b-', alpha=0.8)
    ax.set_title('Regression Loss (MSE)'); ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(epochs, [d['classification'] for d in train_data], 'b-', alpha=0.8)
    ax.set_title('Classification Loss (BCE)'); ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(epochs, [d['mse'] for d in val_data], 'r-', label='MSE', alpha=0.8)
    ax.plot(epochs, [d['rmse'] for d in val_data], 'g-', label='RMSE', alpha=0.8)
    ax.set_title('Val Regression'); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(epochs, [d['ci'] for d in val_data], 'purple', alpha=0.8)
    ax.set_title('Val CI'); ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.plot(epochs, [d['auc'] for d in val_data], 'orange', label='AUC', alpha=0.8)
    ax.plot(epochs, [d['aupr'] for d in val_data], 'cyan', label='AUPR', alpha=0.8)
    ax.set_title('Val Classification'); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


def viz_joint_training_curves(save_path):
    """联合训练曲线"""
    if not os.path.exists(JOINT_HISTORY):
        print(f"[Skip] Joint history not found")
        return
    with open(JOINT_HISTORY) as f:
        history = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Joint Training Curves (KIBA + DAVIS)', fontsize=14, fontweight='bold')

    # 检查 history 结构
    if 'kiba_val' in history:
        kiba_v = history['kiba_val']
        davis_v = history['davis_val']
        epochs = range(1, len(kiba_v) + 1)

        ax = axes[0, 0]
        ax.plot(epochs, [d['total_loss'] for d in kiba_v], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d['total_loss'] for d in davis_v], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val Total Loss'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        ax.plot(epochs, [d['mse'] for d in kiba_v], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d['mse'] for d in davis_v], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val MSE'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[0, 2]
        ax.plot(epochs, [d['rmse'] for d in kiba_v], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d['rmse'] for d in davis_v], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val RMSE'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        ax.plot(epochs, [d['r2'] for d in kiba_v], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d['r2'] for d in davis_v], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val R²'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        ax.plot(epochs, [d['ci'] for d in kiba_v], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d['ci'] for d in davis_v], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val CI'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 2]
        ax.plot(epochs, [d['auc'] for d in kiba_v], 'b-', label='KIBA AUC', alpha=0.8)
        ax.plot(epochs, [d['auc'] for d in davis_v], 'r-', label='DAVIS AUC', alpha=0.8)
        ax.plot(epochs, [d['aupr'] for d in kiba_v], 'b--', label='KIBA AUPR', alpha=0.5)
        ax.plot(epochs, [d['aupr'] for d in davis_v], 'r--', label='DAVIS AUPR', alpha=0.5)
        ax.set_title('Val AUC & AUPR'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    elif 'train_kiba' in history:
        kiba_t = history['train_kiba']
        davis_t = history['train_davis']
        val_kiba = history['val_kiba']
        val_davis = history['val_davis']
        epochs = range(1, len(kiba_t) + 1)

        ax = axes[0, 0]
        ax.plot(epochs, [d.get('total', d.get('total_loss', 0)) for d in kiba_t], 'b-', label='KIBA Train', alpha=0.8)
        ax.plot(epochs, [d.get('total', d.get('total_loss', 0)) for d in davis_t], 'r-', label='DAVIS Train', alpha=0.8)
        ax.set_title('Train Loss'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        ax.plot(epochs, [d.get('total_loss', d.get('total', 0)) for d in val_kiba], 'b-', label='KIBA Val', alpha=0.8)
        ax.plot(epochs, [d.get('total_loss', d.get('total', 0)) for d in val_davis], 'r-', label='DAVIS Val', alpha=0.8)
        ax.set_title('Val Loss'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[0, 2]
        ax.plot(epochs, [d.get('mse', 0) for d in val_kiba], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d.get('mse', 0) for d in val_davis], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val MSE'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        ax.plot(epochs, [d.get('rmse', 0) for d in val_kiba], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d.get('rmse', 0) for d in val_davis], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val RMSE'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        ax.plot(epochs, [d.get('ci', 0) for d in val_kiba], 'b-', label='KIBA', alpha=0.8)
        ax.plot(epochs, [d.get('ci', 0) for d in val_davis], 'r-', label='DAVIS', alpha=0.8)
        ax.set_title('Val CI'); ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1, 2]
        ax.plot(epochs, [d.get('auc', 0) for d in val_kiba], 'b-', label='KIBA AUC', alpha=0.8)
        ax.plot(epochs, [d.get('auc', 0) for d in val_davis], 'r-', label='DAVIS AUC', alpha=0.8)
        ax.set_title('Val AUC'); ax.legend(); ax.grid(True, alpha=0.3)
    else:
        # fallback: 可能是 train/val 格式
        train_data = history.get('train', [])
        val_data = history.get('val', [])
        epochs = range(1, len(train_data) + 1)
        ax = axes[0, 0]
        ax.plot(epochs, [d.get('total', 0) for d in train_data], 'b-', alpha=0.8)
        ax.set_title('Train Loss'); ax.grid(True, alpha=0.3)
        ax = axes[1, 1]
        ax.plot(epochs, [d.get('ci', 0) for d in val_data], 'purple', alpha=0.8)
        ax.set_title('Val CI'); ax.grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel('Epoch')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


def viz_scatter(aff_true, aff_pred, dataset_name, save_path):
    """预测 vs 真实散点图"""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(aff_true, aff_pred, alpha=0.25, s=8, c='steelblue', edgecolors='none')

    mn, mx = min(aff_true.min(), aff_pred.min()), max(aff_true.max(), aff_pred.max())
    ax.plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='y = x')

    z = np.polyfit(aff_true, aff_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(mn, mx, 100)
    ax.plot(x_line, p(x_line), 'g-', lw=1.5, alpha=0.8,
            label=f'Fit: y={z[0]:.3f}x+{z[1]:.3f}')

    r, _ = pearsonr(aff_true, aff_pred)
    ax.set_title(f'{dataset_name} — Predicted vs True Affinity\nPearson r = {r:.4f}',
                 fontsize=13)
    ax.set_xlabel('True Affinity'); ax.set_ylabel('Predicted Affinity')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


def viz_roc_pr(lab_true, lab_pred_prob, dataset_name, save_path):
    """ROC + PR 曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'{dataset_name} — Classification Curves', fontsize=14, fontweight='bold')

    fpr, tpr, _ = roc_curve(lab_true, lab_pred_prob)
    roc_auc_val = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, 'b-', lw=2, label=f'AUC = {roc_auc_val:.4f}')
    axes[0].plot([0, 1], [0, 1], 'r--', lw=1)
    axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
    axes[0].set_title('ROC Curve'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    prec, rec, _ = precision_recall_curve(lab_true, lab_pred_prob)
    pr_auc_val = auc(rec, prec)
    axes[1].plot(rec, prec, 'g-', lw=2, label=f'AUPR = {pr_auc_val:.4f}')
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


@torch.no_grad()
def viz_expert_routing(model, loaders, save_path):
    """专家路由分布 (两个数据集对比)"""
    base = model.base

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Expert Routing Distribution', fontsize=14, fontweight='bold')

    for col, (ds_name, loader) in enumerate(loaders.items()):
        # 收集路由
        routing_per_layer = {i: [] for i in range(len(base.moe_layers))}
        n_collected = 0
        for drug, prot, _, _ in loader:
            drug, prot = drug.to(DEVICE), prot.to(DEVICE)
            drug_h = base.drug_encoder(drug)
            prot_h = base.prot_encoder(prot)
            dc, pc = base.cross_attention(drug_h, prot_h)
            h = torch.cat([dc, pc], dim=-1)
            for i, moe_layer in enumerate(base.moe_layers):
                _, selected, _ = moe_layer.router(h)
                routing_per_layer[i].append(selected.cpu().numpy())
                h, _ = moe_layer(h)
            n_collected += drug.size(0)
            if n_collected >= 2000:
                break

        for row in range(2):
            routing = np.concatenate(routing_per_layer[row]).flatten()
            n_experts = base.moe_layers[row].num_routed_experts
            counts = np.bincount(routing, minlength=n_experts)
            pct = counts / counts.sum() * 100

            ax = axes[row][col]
            bars = ax.bar(range(n_experts), pct, color=plt.cm.Set2(np.arange(n_experts)),
                          edgecolor='gray', alpha=0.85)
            ax.axhline(y=100 / n_experts * 2, color='r', linestyle='--', alpha=0.5,
                       label=f'Ideal ({100/n_experts*2:.0f}%)')
            ax.set_xlabel('Expert Index')
            ax.set_ylabel('Activation %')
            ax.set_title(f'{ds_name} — MoE Layer {row}')
            ax.legend(); ax.grid(True, alpha=0.3, axis='y')
            for bar, p in zip(bars, pct):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{p:.1f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


@torch.no_grad()
def viz_tsne(model, loaders, save_path, n_samples=3000):
    """t-SNE 特征可视化 (两个数据集叠加)"""
    base = model.base

    all_feats, all_labels, all_ds = [], [], []
    for ds_name, loader in loaders.items():
        count = 0
        for drug, prot, _, lab in loader:
            drug, prot = drug.to(DEVICE), prot.to(DEVICE)
            drug_h = base.drug_encoder(drug)
            prot_h = base.prot_encoder(prot)
            dc, pc = base.cross_attention(drug_h, prot_h)
            h = torch.cat([dc, pc], dim=-1)
            # 过 MoE 层
            for moe_layer in base.moe_layers:
                h, _ = moe_layer(h)
            all_feats.append(h.cpu().numpy())
            all_labels.append(lab.numpy().flatten())
            all_ds.extend([ds_name] * drug.size(0))
            count += drug.size(0)
            if count >= n_samples:
                break

    feats = np.concatenate(all_feats)
    labels = np.concatenate(all_labels)
    ds_arr = np.array(all_ds[:len(feats)])

    print(f"[Viz] Running t-SNE on {len(feats)} samples...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb = tsne.fit_transform(feats)

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    # (a) 按数据集着色
    ax = axes[0]
    for i, ds in enumerate(DATASETS):
        mask = ds_arr == ds
        ax.scatter(emb[mask, 0], emb[mask, 1], s=6, alpha=0.4,
                   label=ds, c=f'C{i}')
    ax.set_title('Colored by Dataset'); ax.legend(markerscale=3); ax.grid(True, alpha=0.3)

    # (b) 按交互标签着色
    ax = axes[1]
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap='RdYlBu',
                    s=6, alpha=0.4)
    plt.colorbar(sc, ax=ax, label='Interaction')
    ax.set_title('Colored by Interaction Label'); ax.grid(True, alpha=0.3)

    # (c) 分面: KIBA vs DAVIS
    ax = axes[2]
    for i, ds in enumerate(DATASETS):
        mask_ds = ds_arr == ds
        pos = labels[mask_ds] == 1
        neg = ~pos
        ax.scatter(emb[mask_ds][neg, 0], emb[mask_ds][neg, 1], s=6, alpha=0.3,
                   marker='o', label=f'{ds} neg', c=f'C{i*2}')
        ax.scatter(emb[mask_ds][pos, 0], emb[mask_ds][pos, 1], s=6, alpha=0.3,
                   marker='^', label=f'{ds} pos', c=f'C{i*2+1}')
    ax.set_title('Dataset × Label'); ax.legend(markerscale=3, fontsize=8); ax.grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')

    fig.suptitle('t-SNE Visualization of MoE Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


def viz_metrics_comparison(results, save_path):
    """双数据集指标对比柱状图"""
    keys = ['mse', 'rmse', 'ci', 'r2', 'rm2', 'auc', 'aupr', 'f1']
    labels_display = ['MSE↓', 'RMSE↓', 'CI↑', 'R²↑', 'rm²↑', 'AUC↑', 'AUPR↑', 'F1↑']

    kiba_vals = [results['KIBA']['metrics'][k] for k in keys]
    davis_vals = [results['DAVIS']['metrics'][k] for k in keys]

    x = np.arange(len(keys))
    w = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - w/2, kiba_vals, w, label='KIBA', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + w/2, davis_vals, w, label='DAVIS', color='coral', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_display, fontsize=11)
    ax.set_ylabel('Value')
    ax.set_title('DTI-MoE Joint Model — Metrics Comparison (KIBA vs DAVIS)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


def viz_error_distribution(results, save_path):
    """预测误差分布图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Prediction Error Distribution', fontsize=14, fontweight='bold')

    for i, ds in enumerate(DATASETS):
        err = results[ds]['aff_pred'] - results[ds]['aff_true']
        ax = axes[i]
        ax.hist(err, bins=80, color=f'C{i}', alpha=0.7, edgecolor='white', density=True)
        ax.axvline(0, color='red', linestyle='--', lw=1.5)
        ax.set_title(f'{ds}  (mean={err.mean():.4f}, std={err.std():.4f})')
        ax.set_xlabel('Prediction Error'); ax.set_ylabel('Density')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] {save_path}")


# ============================================================
# Main
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print(f"Output: {OUTPUT_DIR}\n")

    # 加载
    model = load_joint_model()
    loaders = load_data()

    # ---- 评估 ----
    results = full_evaluate(model, loaders)

    # 保存评估结果
    metrics_out = {ds: results[ds]['metrics'] for ds in DATASETS}
    with open(os.path.join(OUTPUT_DIR, 'test_metrics.json'), 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\n[Saved] test_metrics.json")

    # ---- 可视化 ----
    print(f"\n{'='*55}")
    print(f"  Generating Visualizations...")
    print(f"{'='*55}\n")

    # 1. 训练曲线
    viz_training_curves_kiba(os.path.join(OUTPUT_DIR, '1_kiba_training_curves.png'))
    viz_joint_training_curves(os.path.join(OUTPUT_DIR, '2_joint_training_curves.png'))

    # 2. 预测散点图
    for ds in DATASETS:
        viz_scatter(results[ds]['aff_true'], results[ds]['aff_pred'], ds,
                    os.path.join(OUTPUT_DIR, f'3_scatter_{ds}.png'))

    # 3. ROC + PR
    for ds in DATASETS:
        viz_roc_pr(results[ds]['lab_true'], results[ds]['lab_pred_prob'], ds,
                   os.path.join(OUTPUT_DIR, f'4_roc_pr_{ds}.png'))

    # 4. 专家路由
    viz_expert_routing(model, loaders,
                       os.path.join(OUTPUT_DIR, '5_expert_routing.png'))

    # 5. t-SNE
    viz_tsne(model, loaders,
             os.path.join(OUTPUT_DIR, '6_tsne_features.png'))

    # 6. 指标对比柱状图
    viz_metrics_comparison(results,
                           os.path.join(OUTPUT_DIR, '7_metrics_comparison.png'))

    # 7. 误差分布
    viz_error_distribution(results,
                           os.path.join(OUTPUT_DIR, '8_error_distribution.png'))

    print(f"\n{'='*55}")
    print(f"  All done! {len(os.listdir(OUTPUT_DIR))} files in {OUTPUT_DIR}")
    print(f"{'='*55}")


if __name__ == '__main__':
    main()
