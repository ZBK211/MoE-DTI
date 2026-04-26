# DTI-MoE: Drug-Target Interaction Prediction with Multi-Modal Mixture-of-Experts

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

面向蛋白质-药物分子靶标相互作用预测的多模态融合系统，覆盖训练、评估、可视化与 Web 演示全链路。

</div>

## Table of Contents

- [Project Overview](#project-overview)
- [Highlights](#highlights)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Web Demo (Streamlit)](#web-demo-streamlit)
- [Training & Evaluation](#training--evaluation)
- [Benchmark Snapshot](#benchmark-snapshot)
- [Reproducibility Notes](#reproducibility-notes)
- [Weights & Large Files](#weights--large-files)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## Project Overview

DTI-MoE 是我们大创项目的开源实现，目标是在 DTI（Drug-Target Interaction）任务上构建一个可复现、可演示、可扩展的工程化方案。项目将三类信息进行融合：

- 分子图结构表征（SMILES -> GNN embedding）
- 蛋白 3D 结构表征（PDB -> residue graph embedding）
- 蛋白序列表征（ESM2 embedding）

最终通过 Mixture-of-Experts 架构完成亲和力回归与相互作用分类的联合建模。

## Highlights

- Multi-modal fusion：结合分子、蛋白 3D、蛋白序列三种模态
- Multi-task learning：同时优化 affinity regression 与 interaction classification
- MoE routing：引入稀疏专家路由以提升模型表达能力
- End-to-end workflow：训练、评估、可视化、Web Demo 一体化
- Reproducibility-first：保留完整脚本与结果图，支持复现实验流程

## Repository Structure

```text
MoE/
├─ app.py                         # Streamlit 演示入口
├─ run_moe.py                     # 训练/测试/可视化统一入口
├─ eval_visualize.py              # 评估与结果图生成脚本
├─ moe_model/                     # DTI-MoE 主模型与训练逻辑
├─ smiles_embedding/              # 分子表征（MolCLR/GCN）
├─ protein_embedding/             # 蛋白结构与多模态表征
├─ data/                          # 处理后的 KIBA / DAVIS 数据
├─ figures/                       # 指标与可视化图
└─ results/                       # 本地训练产物（默认不入 Git）
```

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

如果你使用 CUDA，建议按当前 PyTorch 版本从 PyG 官方 whl 源安装 `torch_scatter/torch_sparse/torch_cluster/torch_spline_conv`。

### 2) Sanity check

```bash
python run_moe.py --mode quick_test
```

## Web Demo (Streamlit)

```bash
streamlit run app.py
```

输入项：

- SMILES 字符串
- PDB 文件
- 蛋白 ID（需能在 `data/esm2_embeddings.npz` 中检索到）

## Training & Evaluation

### Train

```bash
python run_moe.py --mode train --dataset KIBA
python run_moe.py --mode train --dataset DAVIS
```

### Test

```bash
python run_moe.py --mode test --dataset KIBA --checkpoint <checkpoint_path>
python run_moe.py --mode test --dataset DAVIS --checkpoint <checkpoint_path>
```

### Visualization

```bash
python eval_visualize.py
```

## Benchmark Snapshot

来自 `figures/test_metrics.json` 的当前结果：

- KIBA: RMSE `0.4117`, CI `0.8866`, AUC `0.9341`, AUPR `0.8332`
- DAVIS: RMSE `0.4775`, CI `0.8830`, AUC `0.9329`, AUPR `0.8898`

可视化样例：

![KIBA training curve](figures/1_kiba_training_curves.png)
![Joint training curve](figures/2_joint_training_curves.png)

## Reproducibility Notes

- 固定随机种子并记录配置文件
- 使用统一的训练/评估入口脚本
- 保留测试指标与关键图像用于结果核验
- 建议在同一 Python / PyTorch / PyG 版本下复现实验

## Weights & Large Files

GitHub 对单文件大小有限制（100MB），因此仓库默认不跟踪超大 checkpoint。当前仓库保留：

- 完整代码与脚本
- 数据处理流程
- 指标与可视化结果

如需完整训练权重，可通过团队内部存储共享，或自行复现实验生成。

## Roadmap

- 支持更多 DTI 基准数据集
- 增加更细粒度消融实验与统计显著性分析
- 优化在线推理速度与批量预测接口
- 提供 Docker 化部署方案

## Contributing

欢迎 issue 和 PR。请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## Citation

如果本项目对你的研究有帮助，欢迎引用：[CITATION.cff](CITATION.cff)

## License

MIT License. See [LICENSE](LICENSE).
