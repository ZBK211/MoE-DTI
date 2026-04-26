"""
DTI-MoE 快速启动脚本

使用方法:
  python run_moe.py                          # 默认训练KIBA
  python run_moe.py --dataset DAVIS          # 训练DAVIS
  python run_moe.py --dataset KIBA --epochs 50 --batch_size 128
  python run_moe.py --test_only --checkpoint moe_model/runs/xxx/checkpoints/best_model.pth
  python run_moe.py --visualize --checkpoint moe_model/runs/xxx/checkpoints/best_model.pth
"""
import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moe_model.model import build_model, DTIMoE
from moe_model.data_loader import create_data_loaders
from moe_model.evaluate import evaluate, compute_metrics
from moe_model.visualize import (
    generate_all_visualizations, plot_prediction_scatter, 
    plot_roc_pr_curves
)


def quick_test():
    """快速测试模型是否能正常运行"""
    print("=" * 50)
    print("DTI-MoE 模型快速测试")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 构建模型
    model, criterion = build_model(drug_dim=256, prot_dim=1536)
    model = model.to(device)
    
    # 模拟数据
    batch_size = 32
    drug_feat = torch.randn(batch_size, 256).to(device)
    prot_feat = torch.randn(batch_size, 1536).to(device)
    affinity = torch.randn(batch_size, 1).to(device)
    label = torch.randint(0, 2, (batch_size, 1)).float().to(device)
    
    # 前向传播测试
    model.train()
    aff_pred, int_pred, aux_loss = model(drug_feat, prot_feat)
    loss, loss_dict = criterion(aff_pred, int_pred, affinity, label, aux_loss)
    
    print(f"\n前向传播测试通过!")
    print(f"  Affinity预测: {aff_pred.shape}")
    print(f"  Interaction预测: {int_pred.shape}")
    print(f"  总损失: {loss.item():.4f}")
    print(f"  损失分解: {loss_dict}")
    
    # 反向传播测试
    loss.backward()
    print(f"  反向传播测试通过!")
    
    # 参数统计
    params = model.count_parameters()
    print(f"\n模型参数:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    
    print(f"\n{'='*50}")
    print("所有测试通过! 模型准备就绪。")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description='DTI-MoE Runner')
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'test', 'visualize', 'quick_test'])
    parser.add_argument('--dataset', type=str, default='KIBA', choices=['KIBA', 'DAVIS'])
    parser.add_argument('--data_dir', type=str, default='.')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--fold_idx', type=int, default=0)
    args = parser.parse_args()
    
    if args.mode == 'quick_test':
        quick_test()
        return
    
    if args.mode == 'train':
        from moe_model.train import train, parse_args
        # 使用命令行参数
        train_args = parse_args()
        train(train_args)
    
    elif args.mode == 'test':
        if args.checkpoint is None:
            print("请指定 --checkpoint 路径")
            return
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载数据
        _, _, test_loader, data_stats = create_data_loaders(
            base_dir=args.data_dir,
            dataset_name=args.dataset,
            batch_size=args.batch_size,
            fold_idx=args.fold_idx,
        )
        
        # 加载模型
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model, criterion = build_model(
            drug_dim=data_stats['drug_dim'],
            prot_dim=data_stats['protein_dim'],
            config=ckpt.get('config', {})
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(device)
        
        metrics = evaluate(model, criterion, test_loader, device)
        
        print("\n测试结果:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
    
    elif args.mode == 'visualize':
        if args.checkpoint is None:
            print("请指定 --checkpoint 路径")
            return
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        _, _, test_loader, data_stats = create_data_loaders(
            base_dir=args.data_dir,
            dataset_name=args.dataset,
            batch_size=args.batch_size,
            fold_idx=args.fold_idx,
        )
        
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model, criterion = build_model(
            drug_dim=data_stats['drug_dim'],
            prot_dim=data_stats['protein_dim'],
            config=ckpt.get('config', {})
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(device)
        
        run_dir = os.path.dirname(os.path.dirname(args.checkpoint))
        generate_all_visualizations(run_dir, model, test_loader, device)


if __name__ == '__main__':
    main()
