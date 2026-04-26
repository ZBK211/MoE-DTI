# DTI-MoE: 蛋白质-药物分子靶标相互作用预测

本项目是我们大创阶段的核心代码仓，目标是围绕 Drug-Target Interaction (DTI) 场景，构建一个可训练、可评估、可演示的多模态预测系统。我们把分子图表征、蛋白结构表征和多专家融合模型放在一条完整链路里，既关注模型效果，也关注工程可复现性。

## 项目简介

在药物研发流程中，药物分子与蛋白靶标的结合能力预测是重要环节。传统实验成本高、周期长，我们希望通过深度学习模型辅助筛选，提高前期研究效率。

本项目采用了三类信息：
- 分子图结构（SMILES -> 图神经网络表征）
- 蛋白 3D 结构信息（PDB -> 残基图）
- 蛋白序列表征（ESM2 embedding）

并使用 DTI-MoE 结构完成融合预测。

## 主要功能

- KIBA / DAVIS 数据集训练与评估
- 双任务学习（亲和力回归 + 相互作用分类）
- DeepSeek 风格 MoE 融合层
- 可视化评估脚本（散点图、ROC/PR、路由分布、t-SNE）
- Streamlit 本地交互界面（输入 SMILES + PDB + 蛋白 ID）

## 仓库结构

```text
MoE/
├─ app.py                         # Streamlit 演示入口
├─ run_moe.py                     # 训练/测试/可视化统一入口
├─ eval_visualize.py              # 评估与可视化脚本
├─ moe_model/                     # DTI-MoE 主模型与训练逻辑
├─ smiles_embedding/              # 分子表征模型（MolCLR/GCN）
├─ protein_embedding/             # 蛋白结构与多模态表征
├─ data/                          # 处理后的 KIBA / DAVIS 数据
├─ figures/                       # 可视化图与汇总指标
└─ results/                       # 训练结果与检查点（按需保留）
```

## 环境依赖

建议 Python 3.10-3.12，Windows/Linux 均可。

```bash
pip install -r requirements.txt
```

如果你是 CUDA 环境，`torch_scatter/torch_sparse/torch_cluster/torch_spline_conv` 请按对应 PyTorch 版本从 PyG 官方源安装。

## 本地运行（Web 演示）

在项目根目录执行：

```bash
streamlit run app.py
```

启动后终端会输出本地地址（通常是 `http://localhost:8501`），浏览器打开即可使用。

输入项：
- SMILES 字符串
- PDB 文件
- 蛋白 ID（需能在 `data/esm2_embeddings.npz` 中匹配）

## 训练与评估

快速检查模型结构：

```bash
python run_moe.py --mode quick_test
```

训练：

```bash
python run_moe.py --mode train --dataset KIBA
python run_moe.py --mode train --dataset DAVIS
```

测试与可视化：

```bash
python run_moe.py --mode test --dataset KIBA --checkpoint <your_checkpoint>
python eval_visualize.py
```

## 当前结果（示例）

来自 `figures/test_metrics.json`：

- KIBA: RMSE 0.4117, CI 0.8866, AUC 0.9341, AUPR 0.8332
- DAVIS: RMSE 0.4775, CI 0.8830, AUC 0.9329, AUPR 0.8898

## 关于权重文件

由于 GitHub 单文件大小限制（100MB），超大训练检查点默认不纳入仓库历史。仓库中保留：
- 代码与配置
- 数据处理流程
- 指标与可视化结果

如需完整训练权重，可使用团队内部存储或自行复现实验后导出。

## 团队说明

这是我们大创项目的阶段性开源版本。我们希望把“可跑通、可复现、可继续改进”作为代码管理的基本标准，也欢迎同方向同学交流思路、提出改进建议。

## 许可证

本项目采用 MIT License，详见 `LICENSE`。
