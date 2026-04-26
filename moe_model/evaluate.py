"""
DTI-MoE 评估模块

评估指标:
- 回归: MSE, RMSE, Concordance Index (CI), r_m², Pearson Correlation
- 分类: AUC-ROC, AUPR, Accuracy, Precision, Recall, F1-Score
"""
import numpy as np
import torch
from sklearn.metrics import (
    mean_squared_error, r2_score,
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from scipy import stats


def concordance_index(y_true, y_pred):
    """计算Concordance Index (CI)
    
    CI衡量预测值保持真实值排序关系的能力。
    CI = 1.0 表示完美排序，CI = 0.5 等同于随机猜测。
    
    这是DTA任务中最重要的评估指标之一。
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    n = len(y_true)
    concordant = 0
    discordant = 0
    tied = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] != y_true[j]:
                if (y_true[i] > y_true[j] and y_pred[i] > y_pred[j]) or \
                   (y_true[i] < y_true[j] and y_pred[i] < y_pred[j]):
                    concordant += 1
                elif y_pred[i] == y_pred[j]:
                    tied += 1
                else:
                    discordant += 1
    
    total = concordant + discordant + tied
    if total == 0:
        return 0.5
    return (concordant + 0.5 * tied) / total


def concordance_index_fast(y_true, y_pred):
    """快速CI计算 (向量化版本，适用于大规模数据)"""
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # 采样方式加速
    n = len(y_true)
    if n > 5000:
        # 对大数据集采样计算
        np.random.seed(42)
        idx = np.random.choice(n, min(5000, n), replace=False)
        y_true = y_true[idx]
        y_pred = y_pred[idx]
        n = len(y_true)
    
    concordant = 0.0
    total = 0.0
    
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] != y_true[j]:
                total += 1
                if (y_true[i] - y_true[j]) * (y_pred[i] - y_pred[j]) > 0:
                    concordant += 1
                elif y_pred[i] == y_pred[j]:
                    concordant += 0.5
    
    return concordant / max(total, 1)


def rm2_score(y_true, y_pred):
    """计算 r_m² 指标
    
    r_m² = r² × (1 - sqrt(|r² - r0²|))
    其中 r0² 是过原点回归的决定系数
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    r2 = r2_score(y_true, y_pred)
    
    # r0²: 过原点的线性回归
    y_pred_mean = y_pred - np.mean(y_pred)
    y_true_mean = y_true - np.mean(y_true)
    
    ss_res = np.sum((y_true_mean - y_pred_mean) ** 2)
    ss_tot = np.sum(y_true_mean ** 2)
    r0_sq = max(0, 1 - ss_res / max(ss_tot, 1e-10))
    
    rm2 = r2 * (1 - np.sqrt(abs(r2 - r0_sq)))
    return rm2


def compute_metrics(y_true_affinity, y_pred_affinity, y_true_label, y_pred_logits):
    """计算所有评估指标
    
    Args:
        y_true_affinity: 真实亲和力值
        y_pred_affinity: 预测亲和力值
        y_true_label: 真实标签 (0/1)
        y_pred_logits: 预测logits
    
    Returns:
        metrics dict
    """
    y_true_aff = np.array(y_true_affinity).flatten()
    y_pred_aff = np.array(y_pred_affinity).flatten()
    y_true_lab = np.array(y_true_label).flatten()
    y_pred_logit = np.array(y_pred_logits).flatten()
    y_pred_prob = 1 / (1 + np.exp(-y_pred_logit))  # sigmoid
    y_pred_binary = (y_pred_prob >= 0.5).astype(int)
    
    metrics = {}
    
    # ---- 回归指标 ----
    metrics['mse'] = float(mean_squared_error(y_true_aff, y_pred_aff))
    metrics['rmse'] = float(np.sqrt(metrics['mse']))
    metrics['r2'] = float(r2_score(y_true_aff, y_pred_aff))
    metrics['ci'] = float(concordance_index_fast(y_true_aff, y_pred_aff))
    metrics['rm2'] = float(rm2_score(y_true_aff, y_pred_aff))
    
    pearson_r, pearson_p = stats.pearsonr(y_true_aff, y_pred_aff)
    metrics['pearson_r'] = float(pearson_r)
    metrics['pearson_p'] = float(pearson_p)
    
    spearman_r, spearman_p = stats.spearmanr(y_true_aff, y_pred_aff)
    metrics['spearman_r'] = float(spearman_r)
    
    # ---- 分类指标 ----
    try:
        metrics['auc'] = float(roc_auc_score(y_true_lab, y_pred_prob))
    except ValueError:
        metrics['auc'] = 0.5
    
    try:
        metrics['aupr'] = float(average_precision_score(y_true_lab, y_pred_prob))
    except ValueError:
        metrics['aupr'] = 0.0
    
    metrics['accuracy'] = float(accuracy_score(y_true_lab, y_pred_binary))
    metrics['precision'] = float(precision_score(y_true_lab, y_pred_binary, zero_division=0))
    metrics['recall'] = float(recall_score(y_true_lab, y_pred_binary, zero_division=0))
    metrics['f1'] = float(f1_score(y_true_lab, y_pred_binary, zero_division=0))
    
    return metrics


@torch.no_grad()
def evaluate(model, criterion, data_loader, device):
    """在验证/测试集上评估模型
    
    Returns:
        metrics: 包含所有评估指标的字典
    """
    model.eval()
    
    all_aff_true = []
    all_aff_pred = []
    all_lab_true = []
    all_lab_pred = []
    total_loss = 0.0
    n_batches = 0
    
    for drug_feat, prot_feat, affinity, label in data_loader:
        drug_feat = drug_feat.to(device)
        prot_feat = prot_feat.to(device)
        affinity = affinity.to(device)
        label = label.to(device)
        
        aff_pred, int_pred, aux_loss = model(drug_feat, prot_feat)
        loss, _ = criterion(aff_pred, int_pred, affinity, label, aux_loss)
        
        total_loss += loss.item()
        n_batches += 1
        
        all_aff_true.append(affinity.cpu().numpy())
        all_aff_pred.append(aff_pred.cpu().numpy())
        all_lab_true.append(label.cpu().numpy())
        all_lab_pred.append(int_pred.cpu().numpy())
    
    all_aff_true = np.concatenate(all_aff_true)
    all_aff_pred = np.concatenate(all_aff_pred)
    all_lab_true = np.concatenate(all_lab_true)
    all_lab_pred = np.concatenate(all_lab_pred)
    
    metrics = compute_metrics(all_aff_true, all_aff_pred, all_lab_true, all_lab_pred)
    metrics['total_loss'] = total_loss / max(n_batches, 1)
    
    return metrics
