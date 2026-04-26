"""
DTI-MoE 训练脚本

支持:
- KIBA / DAVIS 数据集
- 5折交叉验证
- 多任务学习 (回归 + 分类)
- 学习率Warmup + CosineAnnealing调度
- 早停策略
- TensorBoard日志
- 模型检查点保存
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moe_model.model import build_model
from moe_model.data_loader import create_data_loaders
from moe_model.evaluate import evaluate, compute_metrics


def get_linear_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    """Warmup + Cosine Annealing学习率调度"""
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, criterion, optimizer, scheduler, train_loader, device, epoch, 
                    grad_clip=1.0):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    loss_components = {'regression': 0.0, 'classification': 0.0, 'balance': 0.0}
    n_batches = 0
    
    for batch_idx, (drug_feat, prot_feat, affinity, label) in enumerate(train_loader):
        drug_feat = drug_feat.to(device)
        prot_feat = prot_feat.to(device)
        affinity = affinity.to(device)
        label = label.to(device)
        
        optimizer.zero_grad()
        
        affinity_pred, interaction_pred, aux_loss = model(drug_feat, prot_feat)
        loss, loss_dict = criterion(affinity_pred, interaction_pred, affinity, label, aux_loss)
        
        loss.backward()
        
        # 梯度裁剪
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss_dict['total']
        for k in loss_components:
            loss_components[k] += loss_dict.get(k, 0.0)
        n_batches += 1
        
        if (batch_idx + 1) % 50 == 0:
            avg_loss = total_loss / n_batches
            lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss={avg_loss:.4f} (Reg={loss_components['regression']/n_batches:.4f}, "
                  f"Cls={loss_components['classification']/n_batches:.4f}, "
                  f"Bal={loss_components['balance']/n_batches:.4f}) LR={lr:.6f}")
    
    avg_metrics = {k: v / max(n_batches, 1) for k, v in loss_components.items()}
    avg_metrics['total'] = total_loss / max(n_batches, 1)
    return avg_metrics


def train(args):
    """主训练流程"""
    # ---- 设备设置 ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Device: {device}")
    if device.type == 'cuda':
        print(f"[Train] GPU: {torch.cuda.get_device_name(0)}")
    
    # ---- 输出目录 ----
    timestamp = time.strftime('%b%d_%H-%M-%S')
    run_dir = os.path.join(args.output_dir, f'{args.dataset}_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # 保存配置
    config = vars(args)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print(f"[Train] Output dir: {run_dir}")
    
    # ---- 数据加载 ----
    train_loader, val_loader, test_loader, data_stats = create_data_loaders(
        base_dir=args.data_dir,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        n_folds=args.n_folds,
        fold_idx=args.fold_idx,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    
    # ---- 构建模型 ----
    model_config = {
        'hidden_dim': args.hidden_dim,
        'moe_hidden_dim': args.moe_hidden_dim,
        'n_cross_attn_heads': args.n_heads,
        'num_shared_experts': args.num_shared_experts,
        'num_routed_experts': args.num_routed_experts,
        'top_k': args.top_k,
        'num_moe_layers': args.num_moe_layers,
        'dropout': args.dropout,
        'noise_std': args.noise_std,
        'loss_alpha': args.loss_alpha,
        'loss_beta': args.loss_beta,
        'loss_gamma': args.loss_gamma,
    }
    
    model, criterion = build_model(
        drug_dim=data_stats['drug_dim'],
        prot_dim=data_stats['protein_dim'],
        config=model_config
    )
    model = model.to(device)
    
    # ---- 优化器 ----
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
        eps=1e-8
    )
    
    # ---- 学习率调度 ----
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps)
    print(f"[Train] Total steps: {total_steps}, Warmup steps: {warmup_steps}")
    
    # ---- 训练循环 ----
    best_val_mse = float('inf')
    patience_counter = 0
    history = {'train': [], 'val': [], 'test': None}
    
    print(f"\n{'='*60}")
    print(f"Starting training: {args.dataset} | Fold {args.fold_idx} | {args.epochs} epochs")
    print(f"{'='*60}\n")
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # 训练
        train_metrics = train_one_epoch(
            model, criterion, optimizer, scheduler, train_loader, device, epoch, 
            args.grad_clip
        )
        
        # 验证
        val_metrics = evaluate(model, criterion, val_loader, device)
        
        epoch_time = time.time() - epoch_start
        
        # 日志
        print(f"\nEpoch {epoch}/{args.epochs} ({epoch_time:.1f}s)")
        print(f"  Train - Loss: {train_metrics['total']:.4f} | "
              f"Reg: {train_metrics['regression']:.4f} | Cls: {train_metrics['classification']:.4f}")
        print(f"  Val   - Loss: {val_metrics['total_loss']:.4f} | "
              f"MSE: {val_metrics['mse']:.4f} | RMSE: {val_metrics['rmse']:.4f} | "
              f"CI: {val_metrics['ci']:.4f} | AUC: {val_metrics['auc']:.4f} | "
              f"AUPR: {val_metrics['aupr']:.4f}")
        
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        # 保存最佳模型
        if val_metrics['mse'] < best_val_mse:
            best_val_mse = val_metrics['mse']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'config': model_config,
            }, os.path.join(ckpt_dir, 'best_model.pth'))
            print(f"  ★ New best model saved! Val MSE: {best_val_mse:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping] No improvement for {args.patience} epochs.")
                break
        
        # 定期保存检查点
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(ckpt_dir, f'model_epoch_{epoch}.pth'))
        
        print()
    
    # ---- 测试评估 ----
    print(f"\n{'='*60}")
    print("Loading best model for test evaluation...")
    print(f"{'='*60}\n")
    
    best_ckpt = torch.load(os.path.join(ckpt_dir, 'best_model.pth'), 
                           map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt['model_state_dict'])
    
    test_metrics = evaluate(model, criterion, test_loader, device)
    history['test'] = test_metrics
    
    print(f"Test Results:")
    print(f"  MSE:  {test_metrics['mse']:.4f}")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  CI:   {test_metrics['ci']:.4f}")
    print(f"  r_m²: {test_metrics['rm2']:.4f}")
    print(f"  AUC:  {test_metrics['auc']:.4f}")
    print(f"  AUPR: {test_metrics['aupr']:.4f}")
    print(f"  ACC:  {test_metrics['accuracy']:.4f}")
    print(f"  F1:   {test_metrics['f1']:.4f}")
    
    # 保存训练历史
    # 将numpy类型转换为Python原生类型
    def convert(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj
    
    with open(os.path.join(run_dir, 'history.json'), 'w') as f:
        json.dump(convert(history), f, indent=2)
    
    with open(os.path.join(run_dir, 'test_results.json'), 'w') as f:
        json.dump(convert(test_metrics), f, indent=2)
    
    print(f"\n[Train] All results saved to {run_dir}")
    return test_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='DTI-MoE Training')
    
    # 数据
    parser.add_argument('--data_dir', type=str, default='.', help='数据根目录')
    parser.add_argument('--dataset', type=str, default='KIBA', choices=['KIBA', 'DAVIS'])
    parser.add_argument('--output_dir', type=str, default='results')
    
    # 交叉验证
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--fold_idx', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    
    # 模型架构
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--moe_hidden_dim', type=int, default=1024)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--num_shared_experts', type=int, default=2)
    parser.add_argument('--num_routed_experts', type=int, default=8)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--num_moe_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--noise_std', type=float, default=0.1)
    
    # 训练
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--save_every', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=0)
    
    # 损失权重
    parser.add_argument('--loss_alpha', type=float, default=1.0, help='回归损失权重')
    parser.add_argument('--loss_beta', type=float, default=0.5, help='分类损失权重')
    parser.add_argument('--loss_gamma', type=float, default=0.01, help='负载均衡损失权重')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
