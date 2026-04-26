"""
DTI-MoE 可视化工具

生成:
1. 训练曲线 (损失、各指标)
2. 专家负载分布图
3. t-SNE特征可视化
4. 预测值 vs 真实值散点图
5. ROC曲线和PR曲线
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, precision_recall_curve, auc


plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 10


def plot_training_curves(history, save_path):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    train_data = history['train']
    val_data = history['val']
    epochs = range(1, len(train_data) + 1)

    # Total Loss
    ax = axes[0, 0]
    ax.plot(epochs, [d['total'] for d in train_data], 'b-', label='Train', alpha=0.8)
    ax.plot(epochs, [d['total_loss'] for d in val_data], 'r-', label='Val', alpha=0.8)
    ax.set_title('Total Loss')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Regression Loss
    ax = axes[0, 1]
    ax.plot(epochs, [d['regression'] for d in train_data], 'b-', label='Train Reg', alpha=0.8)
    ax.set_title('Regression Loss (MSE)')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Classification Loss
    ax = axes[0, 2]
    ax.plot(epochs, [d['classification'] for d in train_data], 'b-', label='Train Cls', alpha=0.8)
    ax.set_title('Classification Loss (BCE)')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Validation MSE & RMSE
    ax = axes[1, 0]
    ax.plot(epochs, [d['mse'] for d in val_data], 'r-', label='MSE', alpha=0.8)
    ax.plot(epochs, [d['rmse'] for d in val_data], 'g-', label='RMSE', alpha=0.8)
    ax.set_title('Val Regression Metrics')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Validation CI
    ax = axes[1, 1]
    ax.plot(epochs, [d['ci'] for d in val_data], 'purple', label='CI', alpha=0.8)
    ax.set_title('Val Concordance Index')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Validation AUC & AUPR
    ax = axes[1, 2]
    ax.plot(epochs, [d['auc'] for d in val_data], 'orange', label='AUC', alpha=0.8)
    ax.plot(epochs, [d['aupr'] for d in val_data], 'cyan', label='AUPR', alpha=0.8)
    ax.set_title('Val Classification Metrics')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] Training curves saved to {save_path}")


def plot_prediction_scatter(y_true, y_pred, save_path, title='Affinity Prediction'):
    """预测值 vs 真实值散点图"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    ax.scatter(y_true, y_pred, alpha=0.3, s=10, c='steelblue', edgecolors='none')

    # 对角线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='y=x')

    # 拟合线
    z = np.polyfit(y_true.flatten(), y_pred.flatten(), 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    ax.plot(x_line, p(x_line), 'g-', linewidth=1.5, alpha=0.8,
            label=f'Fit: y={z[0]:.3f}x+{z[1]:.3f}')

    from scipy.stats import pearsonr
    r, _ = pearsonr(y_true.flatten(), y_pred.flatten())
    ax.set_title(f'{title}\nPearson r = {r:.4f}')
    ax.set_xlabel('True Affinity')
    ax.set_ylabel('Predicted Affinity')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] Scatter plot saved to {save_path}")


def plot_roc_pr_curves(y_true, y_pred_prob, save_path):
    """ROC曲线和PR曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {roc_auc:.4f}')
    axes[0].plot([0, 1], [0, 1], 'r--', linewidth=1)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # PR
    precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
    pr_auc = auc(recall, precision)
    axes[1].plot(recall, precision, 'g-', linewidth=2, label=f'AUPR = {pr_auc:.4f}')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] ROC/PR curves saved to {save_path}")


@torch.no_grad()
def plot_expert_routing(model, data_loader, device, save_path):
    """可视化专家路由分布"""
    model.eval()

    all_routing = {i: [] for i in range(len(model.moe_layers))}

    # 收集路由信息
    for drug_feat, prot_feat, _, _ in data_loader:
        drug_feat = drug_feat.to(device)
        prot_feat = prot_feat.to(device)

        # 前向传播收集中间结果
        drug_h = model.drug_encoder(drug_feat)
        prot_h = model.prot_encoder(prot_feat)
        drug_cross, prot_cross = model.cross_attention(drug_h, prot_h)
        h = torch.cat([drug_cross, prot_cross], dim=-1)

        for i, moe_layer in enumerate(model.moe_layers):
            _, selected, logits = moe_layer.router(h if i == 0 else h)
            all_routing[i].append(selected.cpu().numpy())
            h, _ = moe_layer(h if i == 0 else h)
        break  # 只用一个batch

    n_layers = len(model.moe_layers)
    fig, axes = plt.subplots(1, n_layers, figsize=(7 * n_layers, 5))
    if n_layers == 1:
        axes = [axes]

    for i in range(n_layers):
        routing = np.concatenate(all_routing[i])  # (B, top_k)
        n_experts = model.moe_layers[i].num_routed_experts
        counts = np.bincount(routing.flatten(), minlength=n_experts)

        axes[i].bar(range(n_experts), counts, color='steelblue', alpha=0.8)
        axes[i].set_xlabel('Expert Index')
        axes[i].set_ylabel('Activation Count')
        axes[i].set_title(f'MoE Layer {i} - Expert Routing Distribution')
        axes[i].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] Expert routing saved to {save_path}")


@torch.no_grad()
def plot_feature_tsne(model, data_loader, device, save_path, n_samples=2000):
    """t-SNE可视化特征空间"""
    model.eval()

    features = []
    labels = []

    for drug_feat, prot_feat, _, label in data_loader:
        drug_feat = drug_feat.to(device)
        prot_feat = prot_feat.to(device)

        drug_h = model.drug_encoder(drug_feat)
        prot_h = model.prot_encoder(prot_feat)
        drug_cross, prot_cross = model.cross_attention(drug_h, prot_h)
        h = torch.cat([drug_cross, prot_cross], dim=-1)

        features.append(h.cpu().numpy())
        labels.append(label.numpy().flatten())

        if sum(len(f) for f in features) >= n_samples:
            break

    features = np.concatenate(features)[:n_samples]
    labels = np.concatenate(labels)[:n_samples]

    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1],
                         c=labels, cmap='RdYlBu', s=10, alpha=0.6)
    plt.colorbar(scatter, ax=ax, label='Interaction Label')
    ax.set_title('t-SNE Visualization of Drug-Target Interaction Features')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"[Viz] t-SNE plot saved to {save_path}")


def generate_all_visualizations(run_dir, model, data_loader, device):
    """生成所有可视化图表"""
    viz_dir = os.path.join(run_dir, 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)

    # 训练曲线
    history_path = os.path.join(run_dir, 'history.json')
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        plot_training_curves(history, os.path.join(viz_dir, 'training_curves.png'))

    # 专家路由分布
    plot_expert_routing(model, data_loader, device,
                        os.path.join(viz_dir, 'expert_routing.png'))

    # t-SNE特征
    plot_feature_tsne(model, data_loader, device,
                      os.path.join(viz_dir, 'feature_tsne.png'))

    print(f"[Viz] All visualizations saved to {viz_dir}")
