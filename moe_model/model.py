"""
DTI-MoE: 基于DeepSeek-MoE架构的药物-靶标亲和力预测模型

核心创新点:
1. 跨模态门控注意力 (Cross-Modal Gated Attention) - 药物与蛋白质特征的深度交互
2. DeepSeekMoE风格的稀疏专家混合层 - 共享专家 + Top-K路由专家
3. 多任务学习 - 亲和力回归 + 相互作用分类联合训练
4. 专家负载均衡损失 - 防止专家塌缩，促进专家多样化利用
5. 残差门控与LayerNorm稳定训练

参考文献:
- DeepSeekMoE (Dai et al., 2024): Fine-Grained Expert Segmentation
- Switch Transformers (Fedus et al., 2022): Simplified MoE Routing
- MoLFormer + DTA-specific architectures
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础模块
# ============================================================

class SwiGLU(nn.Module):
    """SwiGLU激活函数 (Shazeer, 2020)
    
    比ReLU/GELU更适合深层MLP，被LLaMA、DeepSeek等广泛采用
    """
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.w3 = nn.Linear(in_dim, hidden_dim, bias=False)
    
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization
    
    比LayerNorm计算更高效，性能相当
    """
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


# ============================================================
# 跨模态注意力机制
# ============================================================

class CrossModalGatedAttention(nn.Module):
    """跨模态门控注意力模块
    
    允许药物和蛋白质特征进行深度信息交互:
    - 药物特征作为Query, 蛋白质特征作为Key/Value (及反方向)
    - 引入门控机制控制跨模态信息流动量
    - 残差连接保持原始特征不丢失
    """
    
    def __init__(self, drug_dim, prot_dim, hidden_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        assert hidden_dim % n_heads == 0
        
        # 药物 -> 蛋白质 注意力
        self.drug_q = nn.Linear(drug_dim, hidden_dim)
        self.prot_k = nn.Linear(prot_dim, hidden_dim)
        self.prot_v = nn.Linear(prot_dim, hidden_dim)
        
        # 蛋白质 -> 药物 注意力
        self.prot_q = nn.Linear(prot_dim, hidden_dim)
        self.drug_k = nn.Linear(drug_dim, hidden_dim)
        self.drug_v = nn.Linear(drug_dim, hidden_dim)
        
        # 门控机制
        self.drug_gate = nn.Sequential(
            nn.Linear(drug_dim + hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.prot_gate = nn.Sequential(
            nn.Linear(prot_dim + hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # 输出投影
        self.drug_out = nn.Linear(hidden_dim, hidden_dim)
        self.prot_out = nn.Linear(hidden_dim, hidden_dim)
        
        # 归一化
        self.drug_norm = RMSNorm(hidden_dim)
        self.prot_norm = RMSNorm(hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
    
    def _attention(self, q, k, v):
        """标准缩放点积注意力"""
        B = q.size(0)
        # (B, n_heads, 1, head_dim)
        q = q.view(B, self.n_heads, self.head_dim).unsqueeze(2)
        k = k.view(B, self.n_heads, self.head_dim).unsqueeze(2)
        v = v.view(B, self.n_heads, self.head_dim).unsqueeze(2)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, v)  # (B, n_heads, 1, head_dim)
        out = out.squeeze(2).reshape(B, self.hidden_dim)
        return out
    
    def forward(self, drug_feat, prot_feat):
        """
        Args:
            drug_feat: (B, drug_dim)
            prot_feat: (B, prot_dim)
        Returns:
            drug_cross: (B, hidden_dim) - 融合蛋白质信息的药物特征
            prot_cross: (B, hidden_dim) - 融合药物信息的蛋白质特征
        """
        # 药物关注蛋白质
        d_q = self.drug_q(drug_feat)
        p_k = self.prot_k(prot_feat)
        p_v = self.prot_v(prot_feat)
        drug_attn = self._attention(d_q, p_k, p_v)
        
        # 蛋白质关注药物
        p_q = self.prot_q(prot_feat)
        d_k = self.drug_k(drug_feat)
        d_v = self.drug_v(drug_feat)
        prot_attn = self._attention(p_q, d_k, d_v)
        
        # 门控融合
        drug_g = self.drug_gate(torch.cat([drug_feat, drug_attn], dim=-1))
        drug_cross = self.drug_out(drug_g * drug_attn)
        drug_cross = self.drug_norm(drug_cross)
        
        prot_g = self.prot_gate(torch.cat([prot_feat, prot_attn], dim=-1))
        prot_cross = self.prot_out(prot_g * prot_attn)
        prot_cross = self.prot_norm(prot_cross)
        
        return drug_cross, prot_cross


# ============================================================
# MoE专家模块
# ============================================================

class Expert(nn.Module):
    """单个专家网络 - 使用SwiGLU激活的前馈网络"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            SwiGLU(input_dim, hidden_dim, output_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)


class TopKRouter(nn.Module):
    """Top-K稀疏路由器
    
    基于Switch Transformer和DeepSeekMoE的路由机制:
    - 对每个输入sample，选择得分最高的K个专家
    - 使用softmax归一化的门控权重
    - 添加噪声促进探索 (训练时)
    """
    
    def __init__(self, input_dim, num_experts, top_k=2, noise_std=0.1):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.noise_std = noise_std
        self.gate = nn.Linear(input_dim, num_experts, bias=False)
    
    def forward(self, x):
        """
        Args:
            x: (B, input_dim)
        Returns:
            router_weights: (B, top_k) - 归一化的路由权重
            selected_experts: (B, top_k) - 选中的专家索引
            router_logits: (B, num_experts) - 原始路由分数 (用于计算负载均衡损失)
        """
        logits = self.gate(x)
        
        # 训练时添加噪声促进专家探索
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise
        
        # Top-K选择
        top_k_logits, selected_experts = torch.topk(logits, self.top_k, dim=-1)
        router_weights = F.softmax(top_k_logits, dim=-1)
        
        return router_weights, selected_experts, logits


class DeepSeekMoELayer(nn.Module):
    """DeepSeek-MoE风格的混合专家层
    
    创新点:
    1. 共享专家 (Shared Experts): 始终激活，捕获通用模式
    2. 路由专家 (Routed Experts): Top-K选择，捕获特异性模式
    3. 细粒度专家分割: 使用更多小专家代替少量大专家
    4. 负载均衡损失: 确保所有专家被均匀利用
    """
    
    def __init__(self, input_dim, hidden_dim, output_dim, 
                 num_shared_experts=2, num_routed_experts=8, top_k=2,
                 dropout=0.1, noise_std=0.1):
        super().__init__()
        
        self.num_shared_experts = num_shared_experts
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k
        
        # 共享专家 - 总是参与计算
        self.shared_experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim, dropout)
            for _ in range(num_shared_experts)
        ])
        
        # 路由专家 - 通过Router选择性激活
        self.routed_experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim, dropout)
            for _ in range(num_routed_experts)
        ])
        
        # 路由器
        self.router = TopKRouter(input_dim, num_routed_experts, top_k, noise_std)
        
        # 融合门控 - 加权融合共享专家和路由专家的输出
        self.fusion_gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.Sigmoid()
        )
        
        # 残差连接和归一化
        self.norm = RMSNorm(output_dim)
        self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (B, input_dim)
        Returns:
            output: (B, output_dim)
            aux_loss: scalar - 负载均衡辅助损失
        """
        B = x.size(0)
        residual = self.residual_proj(x)
        
        # ---- 共享专家输出 ----
        shared_out = torch.stack([expert(x) for expert in self.shared_experts], dim=0)
        shared_out = shared_out.mean(dim=0)  # (B, output_dim)
        
        # ---- 路由专家输出 ----
        router_weights, selected_experts, router_logits = self.router(x)
        # router_weights: (B, top_k), selected_experts: (B, top_k)
        
        # 收集选中专家的输出并加权
        routed_out = torch.zeros(B, self.routed_experts[0].net[0].w2.out_features, 
                                  device=x.device)
        
        for k in range(self.top_k):
            expert_idx = selected_experts[:, k]  # (B,)
            weight = router_weights[:, k].unsqueeze(-1)  # (B, 1)
            
            for i in range(self.num_routed_experts):
                mask = (expert_idx == i)
                if mask.any():
                    expert_input = x[mask]
                    expert_output = self.routed_experts[i](expert_input)
                    routed_out[mask] += weight[mask] * expert_output
        
        # ---- 融合共享专家和路由专家 ----
        gate = self.fusion_gate(torch.cat([shared_out, routed_out], dim=-1))
        fused = gate * shared_out + (1 - gate) * routed_out
        
        # 残差连接 + 归一化
        output = self.norm(fused + residual)
        output = self.dropout(output)
        
        # ---- 计算负载均衡损失 ----
        aux_loss = self._load_balance_loss(router_logits, selected_experts)
        
        return output, aux_loss
    
    def _load_balance_loss(self, router_logits, selected_experts):
        """计算负载均衡损失 (Switch Transformer Style)
        
        目的: 让每个专家处理的样本数量尽量均匀
        L_balance = N * Σ(f_i * P_i)
        - f_i: 分配到专家i的样本比例
        - P_i: 路由到专家i的平均概率
        """
        num_experts = self.num_routed_experts
        B = router_logits.size(0)
        
        # f_i: 每个专家被选中的频率
        one_hot = F.one_hot(selected_experts, num_experts).float()  # (B, top_k, N_exp)
        tokens_per_expert = one_hot.sum(dim=1).mean(dim=0)  # (N_exp,)
        
        # P_i: 路由概率的均值
        router_probs = F.softmax(router_logits, dim=-1)  # (B, N_exp)
        avg_probs = router_probs.mean(dim=0)  # (N_exp,)
        
        aux_loss = num_experts * (tokens_per_expert * avg_probs).sum()
        return aux_loss


# ============================================================
# 特征增强模块
# ============================================================

class ModalityEncoder(nn.Module):
    """模态特定编码器
    
    将原始嵌入特征投影到统一的隐藏空间，并进行特征增强
    """
    
    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.encoder(x)


# ============================================================
# 主模型: DTI-MoE
# ============================================================

class DTIMoE(nn.Module):
    """DTI-MoE: Drug-Target Interaction Mixture-of-Experts Model
    
    完整架构:
    ┌──────────────┐     ┌──────────────────┐
    │ Drug Emb(768)│     │ Protein Emb(1536)│
    └──────┬───────┘     └────────┬─────────┘
           │                      │
    ┌──────▼───────┐     ┌────────▼─────────┐
    │ Drug Encoder │     │ Protein Encoder  │
    │   (→ 512)    │     │   (→ 512)        │
    └──────┬───────┘     └────────┬─────────┘
           │                      │
           └──────┬───────────────┘
                  │
    ┌─────────────▼──────────────┐
    │  Cross-Modal Gated Attn   │
    │  Drug↔Protein Interaction │
    └─────────────┬──────────────┘
                  │ concat [drug_cross, prot_cross] = 1024
    ┌─────────────▼──────────────┐
    │     DeepSeek-MoE Layer 1   │
    │ (2 shared + 8 routed exp) │
    └─────────────┬──────────────┘
                  │
    ┌─────────────▼──────────────┐
    │     DeepSeek-MoE Layer 2   │
    │ (2 shared + 8 routed exp) │
    └─────────────┬──────────────┘
                  │
       ┌──────────┴──────────┐
       │                     │
    ┌──▼──────────┐   ┌─────▼────────┐
    │ Regression  │   │Classification│
    │ Head→affin. │   │ Head→binary  │
    └─────────────┘   └──────────────┘
    """
    
    def __init__(self, 
                 drug_dim=256,
                 prot_dim=1536,
                 hidden_dim=512,
                 moe_hidden_dim=1024,
                 n_cross_attn_heads=4,
                 num_shared_experts=2,
                 num_routed_experts=8,
                 top_k=2,
                 num_moe_layers=2,
                 dropout=0.1,
                 noise_std=0.1):
        super().__init__()
        
        self.drug_dim = drug_dim
        self.prot_dim = prot_dim
        self.hidden_dim = hidden_dim
        
        # ---- 模态编码器 ----
        self.drug_encoder = ModalityEncoder(drug_dim, hidden_dim, dropout)
        self.prot_encoder = ModalityEncoder(prot_dim, hidden_dim, dropout)
        
        # ---- 跨模态注意力 ----
        self.cross_attention = CrossModalGatedAttention(
            drug_dim=hidden_dim, 
            prot_dim=hidden_dim,
            hidden_dim=hidden_dim,
            n_heads=n_cross_attn_heads,
            dropout=dropout
        )
        
        # ---- MoE层堆叠 ----
        moe_input_dim = hidden_dim * 2  # drug_cross + prot_cross 拼接
        self.moe_layers = nn.ModuleList()
        for i in range(num_moe_layers):
            in_dim = moe_input_dim if i == 0 else hidden_dim
            self.moe_layers.append(
                DeepSeekMoELayer(
                    input_dim=in_dim,
                    hidden_dim=moe_hidden_dim,
                    output_dim=hidden_dim,
                    num_shared_experts=num_shared_experts,
                    num_routed_experts=num_routed_experts,
                    top_k=top_k,
                    dropout=dropout,
                    noise_std=noise_std
                )
            )
        
        # ---- 预测头 ----
        # 回归头: 预测结合亲和力
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # 分类头: 预测是否存在相互作用
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # 参数初始化
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, drug_feat, prot_feat):
        """
        Args:
            drug_feat: (B, 768) 药物分子嵌入
            prot_feat: (B, 1536) 蛋白质融合嵌入
        
        Returns:
            affinity_pred: (B, 1) 预测亲和力
            interaction_pred: (B, 1) 预测相互作用概率(logit)
            total_aux_loss: scalar 负载均衡辅助损失
        """
        # 模态编码
        drug_h = self.drug_encoder(drug_feat)   # (B, 512)
        prot_h = self.prot_encoder(prot_feat)   # (B, 512)
        
        # 跨模态注意力
        drug_cross, prot_cross = self.cross_attention(drug_h, prot_h)
        
        # 拼接交互特征
        fused = torch.cat([drug_cross, prot_cross], dim=-1)  # (B, 1024)
        
        # MoE层处理
        total_aux_loss = 0.0
        h = fused
        for moe_layer in self.moe_layers:
            h, aux_loss = moe_layer(h)
            total_aux_loss += aux_loss
        
        # 多任务预测
        affinity_pred = self.regression_head(h)           # (B, 1)
        interaction_pred = self.classification_head(h)    # (B, 1)
        
        return affinity_pred, interaction_pred, total_aux_loss
    
    def get_expert_utilization(self):
        """获取每个MoE层的专家利用率统计 (用于可视化)"""
        stats = {}
        for i, moe_layer in enumerate(self.moe_layers):
            stats[f'layer_{i}'] = {
                'num_shared': moe_layer.num_shared_experts,
                'num_routed': moe_layer.num_routed_experts,
                'top_k': moe_layer.top_k,
            }
        return stats
    
    def count_parameters(self):
        """统计模型参数量"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}


# ============================================================
# 损失函数
# ============================================================

class DTIMoELoss(nn.Module):
    """DTI-MoE多任务损失函数
    
    L_total = α * L_regression + β * L_classification + γ * L_balance
    
    - L_regression: MSE Loss for affinity prediction
    - L_classification: Binary Cross-Entropy for interaction prediction  
    - L_balance: Load balancing auxiliary loss for MoE routing
    """
    
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.01):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, affinity_pred, interaction_pred, affinity_true, label_true, aux_loss):
        """
        Args:
            affinity_pred: (B, 1)
            interaction_pred: (B, 1) logits
            affinity_true: (B, 1) 
            label_true: (B, 1)
            aux_loss: scalar from MoE routing
        
        Returns:
            total_loss, loss_dict
        """
        reg_loss = self.mse(affinity_pred, affinity_true)
        cls_loss = self.bce(interaction_pred, label_true)
        balance_loss = aux_loss
        
        total_loss = self.alpha * reg_loss + self.beta * cls_loss + self.gamma * balance_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'regression': reg_loss.item(),
            'classification': cls_loss.item(),
            'balance': balance_loss.item() if torch.is_tensor(balance_loss) else balance_loss,
        }
        
        return total_loss, loss_dict


def build_model(drug_dim=256, prot_dim=1536, config=None):
    """构建DTI-MoE模型实例
    
    Args:
        drug_dim: 药物特征维度
        prot_dim: 蛋白质特征维度
        config: 可选的模型配置字典
    
    Returns:
        model, criterion
    """
    if config is None:
        config = {}
    
    model = DTIMoE(
        drug_dim=drug_dim,
        prot_dim=prot_dim,
        hidden_dim=config.get('hidden_dim', 512),
        moe_hidden_dim=config.get('moe_hidden_dim', 1024),
        n_cross_attn_heads=config.get('n_cross_attn_heads', 4),
        num_shared_experts=config.get('num_shared_experts', 2),
        num_routed_experts=config.get('num_routed_experts', 8),
        top_k=config.get('top_k', 2),
        num_moe_layers=config.get('num_moe_layers', 2),
        dropout=config.get('dropout', 0.1),
        noise_std=config.get('noise_std', 0.1),
    )
    
    criterion = DTIMoELoss(
        alpha=config.get('loss_alpha', 1.0),
        beta=config.get('loss_beta', 0.5),
        gamma=config.get('loss_gamma', 0.01),
    )
    
    params = model.count_parameters()
    print(f"[DTI-MoE] Parameters: {params['trainable']:,} trainable / {params['total']:,} total")
    
    return model, criterion
