<div align="center">

# DTI-MoE
### Drug-Target Interaction Prediction with Multi-Modal Mixture-of-Experts

<p>
  <a href="https://github.com/ZBK211/MoE-DTI"><img src="https://img.shields.io/badge/Repo-MoE--DTI-111827?style=for-the-badge&logo=github" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-16A34A?style=for-the-badge" />
</p>

<p>
面向蛋白质-药物分子靶标相互作用预测的多模态融合系统，覆盖训练、评估、可视化与 Web 演示全链路。<br/>
从实验复现到在线演示，保持统一工程入口与可追踪结果产物。
</p>

</div>

---

## Quick Navigation

- [Project Snapshot](#project-snapshot)
- [Feature Matrix](#feature-matrix)
- [Model Architecture](#model-architecture)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Training and Evaluation](#training-and-evaluation)
- [Benchmark Results](#benchmark-results)
- [Visualization Gallery](#visualization-gallery)
- [Reproducibility](#reproducibility)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citation](#citation)

---

## Project Snapshot

DTI-MoE 是我们大创项目的开源实现，围绕 DTI 任务构建可复现、可演示、可扩展的技术路线。

融合三类核心模态：

- 分子图结构表征（SMILES -> GNN embedding）
- 蛋白 3D 结构表征（PDB -> residue graph embedding）
- 蛋白序列表征（ESM2 embedding）

联合优化两个任务：

- Affinity regression
- Interaction classification

---

## Feature Matrix

| Module | Capability | Notes |
|---|---|---|
| Molecular Encoder | SMILES -> Graph embedding | 基于 GNN 的分子表示学习 |
| Protein Encoder | PDB -> Residue graph embedding | 蛋白 3D 拓扑信息编码 |
| Sequence Branch | ESM2 embedding integration | 与结构信息做多模态融合 |
| DTI-MoE Core | Sparse expert routing | 提升跨样本表达能力 |
| Multi-task Head | Regression + Classification | 同时输出亲和力与相互作用概率 |
| Evaluation Suite | Metrics + Curves + Analysis | 支持散点图、ROC/PR、路由分布、t-SNE |
| Streamlit App | Interactive inference demo | 输入 SMILES + PDB + Protein ID 即可预测 |

---

## Model Architecture

```mermaid
flowchart LR
    A[SMILES] --> B[Drug Graph Encoder]
    C[PDB Structure] --> D[Protein 3D Encoder]
    E[ESM2 Embedding] --> F[Sequence Feature]
    D --> G[Protein Fusion]
    F --> G
    B --> H[DTI-MoE Backbone]
    G --> H
    H --> I[Affinity Regression Head]
    H --> J[Interaction Classification Head]
```

---

## Repository Layout

```text
MoE/
├─ app.py                         # Streamlit 演示入口
├─ run_moe.py                     # 训练/测试/可视化统一入口
├─ eval_visualize.py              # 评估与结果图生成
├─ moe_model/                     # DTI-MoE 主模型与训练逻辑
├─ smiles_embedding/              # 分子表征（MolCLR/GCN）
├─ protein_embedding/             # 蛋白结构与多模态表征
├─ data/                          # 处理后的 KIBA / DAVIS 数据
├─ figures/                       # 指标与可视化图
└─ results/                       # 本地训练产物（默认不入 Git）
```

---

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Sanity Check

```bash
python run_moe.py --mode quick_test
```

### Launch Demo

```bash
streamlit run app.py
```

---

## Training and Evaluation

```bash
# Train
python run_moe.py --mode train --dataset KIBA
python run_moe.py --mode train --dataset DAVIS

# Test
python run_moe.py --mode test --dataset KIBA --checkpoint <checkpoint_path>
python run_moe.py --mode test --dataset DAVIS --checkpoint <checkpoint_path>

# Visualize
python eval_visualize.py
```

<details>
<summary><b>Runtime Input Requirement (Streamlit)</b></summary>

- SMILES 字符串
- PDB 文件
- 蛋白 ID（需能在 `data/esm2_embeddings.npz` 中检索到）

</details>

---

## Benchmark Results

当前测试结果（来自 `figures/test_metrics.json`）：

| Dataset | RMSE | CI | AUC | AUPR |
|---|---:|---:|---:|---:|
| KIBA | 0.4117 | 0.8866 | 0.9341 | 0.8332 |
| DAVIS | 0.4775 | 0.8830 | 0.9329 | 0.8898 |

---

## Visualization Gallery

| KIBA Training | Joint Training |
|---|---|
| ![KIBA training](figures/1_kiba_training_curves.png) | ![Joint training](figures/2_joint_training_curves.png) |

| Expert Routing | Feature t-SNE |
|---|---|
| ![Expert routing](figures/5_expert_routing.png) | ![TSNE](figures/6_tsne_features.png) |

---

## Reproducibility

- 统一训练/评估入口脚本
- 可追踪指标与图像产物
- 固定随机种子并记录配置
- 建议锁定 Python / PyTorch / PyG 版本

> Note: GitHub 单文件限制为 100MB，超大 checkpoint 默认不入仓库。

---

## Roadmap

- 支持更多 DTI 基准数据集
- 完善消融实验与统计显著性分析
- 增加批量推理接口与部署脚本
- 提供容器化运行方案

---

## Contributing

欢迎 issue 和 PR。请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## Citation

请参考 [CITATION.cff](CITATION.cff)。

## License

MIT License. See [LICENSE](LICENSE).
