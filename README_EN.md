<div align="center">

# DTI-MoE
### Drug-Target Interaction Prediction with Multi-Modal Mixture-of-Experts

[![English](https://img.shields.io/badge/README-English-16A34A?style=for-the-badge)](README_EN.md)
[![中文](https://img.shields.io/badge/README-中文-2563EB?style=for-the-badge)](README.md)

<img src="assets/cover_dti_moe.svg" alt="DTI-MoE Cover" width="100%"/>

<p>
  <a href="https://github.com/ZBK211/MoE-DTI"><img src="https://img.shields.io/badge/Repo-MoE--DTI-111827?style=for-the-badge&logo=github" /></a>
  <img src="https://img.shields.io/github/stars/ZBK211/MoE-DTI?style=for-the-badge" />
  <img src="https://img.shields.io/github/forks/ZBK211/MoE-DTI?style=for-the-badge" />
  <img src="https://img.shields.io/github/issues/ZBK211/MoE-DTI?style=for-the-badge" />
  <img src="https://img.shields.io/github/last-commit/ZBK211/MoE-DTI?style=for-the-badge" />
  <img src="https://komarev.com/ghpvc/?username=ZBK211&label=Repo%20Views&color=0e75b6&style=for-the-badge" />
</p>

</div>

---

## Overview

DTI-MoE is our open-source implementation for Drug-Target Interaction prediction, designed as a reproducible and extensible pipeline from training to visualization and web inference.

Core modalities:

- Molecular graph features (SMILES -> GNN embedding)
- Protein 3D structural features (PDB -> residue graph embedding)
- Protein sequence features (ESM2 embedding)

Learning objectives:

- Affinity regression
- Interaction classification

---

## Feature Matrix

| Module | Capability | Notes |
|---|---|---|
| Molecular Encoder | SMILES -> Graph embedding | GNN-based molecular representation |
| Protein Encoder | PDB -> Residue graph embedding | Captures protein 3D topology |
| Sequence Branch | ESM2 sequence integration | Multi-modal fusion with structure |
| DTI-MoE Core | Sparse expert routing | Stronger sample-wise representation |
| Multi-task Head | Regression + Classification | Jointly predicts affinity and interaction |
| Evaluation Suite | Metrics + Curves + Analysis | Scatter, ROC/PR, routing stats, t-SNE |
| Streamlit App | Interactive inference demo | Input SMILES + PDB + Protein ID |

---

## Architecture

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

## Quick Start

```bash
pip install -r requirements.txt
python run_moe.py --mode quick_test
streamlit run app.py
```

---

## Train and Evaluate

```bash
# Train
python run_moe.py --mode train --dataset KIBA
python run_moe.py --mode train --dataset DAVIS

# Test
python run_moe.py --mode test --dataset KIBA --checkpoint <checkpoint_path>
python run_moe.py --mode test --dataset DAVIS --checkpoint <checkpoint_path>

# Visualization
python eval_visualize.py
```

---

## Benchmark Snapshot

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

## Open-Source Collaboration

- Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Citation: [CITATION.cff](CITATION.cff)

## License

MIT License. See [LICENSE](LICENSE).
