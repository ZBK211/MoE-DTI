import math
import random
import numpy as np
import pandas as pd
import networkx as nx
from copy import deepcopy

import torch
from torch_geometric.data import Data, Dataset
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT

# ==============================================================================
# 全局化学常量 (与模型参数对齐)
# ==============================================================================
ATOM_LIST = list(range(1, 119))
CHIRALITY_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER
]
BOND_LIST = [BT.SINGLE, BT.DOUBLE, BT.TRIPLE, BT.AROMATIC]
BONDDIR_LIST = [
    Chem.rdchem.BondDir.NONE,
    Chem.rdchem.BondDir.ENDUPRIGHT,
    Chem.rdchem.BondDir.ENDDOWNRIGHT
]

NUM_ATOM_TYPE = len(ATOM_LIST) + 1  # 118 + 1(mask) = 119
NUM_CHIRALITY_TAG = len(CHIRALITY_LIST)  # 4
NUM_BOND_TYPE = len(BOND_LIST) + 1  # 4 + 1(self-loop) = 5
NUM_BOND_DIRECTION = len(BONDDIR_LIST)  # 3


def remove_subgraph(Graph, center, percent=0.2):
    assert percent <= 1
    G = Graph.copy()
    num = int(np.floor(len(G.nodes) * percent))
    removed = []
    temp = [center]

    while len(removed) < num:
        neighbors = []
        if len(temp) < 1: break
        for n in temp:
            if G.has_node(n):
                neighbors.extend([i for i in G.neighbors(n) if i not in temp])
        for n in temp:
            if len(removed) < num:
                if G.has_node(n):
                    G.remove_node(n)
                    removed.append(n)
            else:
                break
        temp = list(set(neighbors) - set(removed))
    return G, removed


class MoleculeDatasetMix(Dataset):
    def __init__(self, csv_path, is_train=True):
        super(MoleculeDatasetMix, self).__init__()
        df = pd.read_csv(csv_path)
        self.is_train = is_train

        smile_col = 'SMILES'
        raw_smiles = df[smile_col].tolist()

        # 过滤无效分子
        self.smiles_data = [s for s in raw_smiles if Chem.MolFromSmiles(s) is not None]
        print(f"Loaded {len(self.smiles_data)} valid molecules from {csv_path}")

    def __len__(self):
        return len(self.smiles_data)

    def __getitem__(self, index):
        mol = Chem.MolFromSmiles(self.smiles_data[index])

        N = mol.GetNumAtoms()
        M = mol.GetNumBonds()

        type_idx, chirality_idx = [], []
        for atom in mol.GetAtoms():
            type_idx.append(ATOM_LIST.index(atom.GetAtomicNum()))
            chirality_idx.append(CHIRALITY_LIST.index(atom.GetChiralTag()))

        x = torch.cat([
            torch.tensor(type_idx, dtype=torch.long).view(-1, 1),
            torch.tensor(chirality_idx, dtype=torch.long).view(-1, 1)
        ], dim=-1)

        row, col, edge_feat = [], [], []
        for bond in mol.GetBonds():
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            row += [start, end]
            col += [end, start]
            feat = [BOND_LIST.index(bond.GetBondType()), BONDDIR_LIST.index(bond.GetBondDir())]
            edge_feat += [feat, feat]

        edge_index = torch.tensor([row, col], dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_feat), dtype=torch.long) if M > 0 else torch.empty((0, 2),
                                                                                                  dtype=torch.long)

        # 非训练阶段直接返回提取到的特征图
        if not self.is_train:
            return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        # 训练阶段：混合增强
        edges = [[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in mol.GetBonds()]
        molGraph = nx.Graph()
        molGraph.add_nodes_from(range(N))
        molGraph.add_edges_from(edges)

        def augment_view():
            aug_type = random.choice(['node', 'edge', 'subgraph'])
            x_aug = deepcopy(x)
            edge_index_aug = deepcopy(edge_index)
            edge_attr_aug = deepcopy(edge_attr)

            if aug_type == 'node':
                num_mask_nodes = max([1, math.floor(0.25 * N)])
                mask_nodes = random.sample(list(range(N)), num_mask_nodes) if N > 0 else []
                for atom_idx in mask_nodes:
                    x_aug[atom_idx, :] = torch.tensor([len(ATOM_LIST), 0])

            elif aug_type == 'edge':
                num_mask_edges = max([0, math.floor(0.25 * M)])
                mask_edges_single = random.sample(list(range(M)), num_mask_edges) if M > 0 else []
                mask_edges = [2 * i for i in mask_edges_single] + [2 * i + 1 for i in mask_edges_single]
                keep_indices = [i for i in range(2 * M) if i not in mask_edges]
                if len(keep_indices) > 0:
                    edge_index_aug = edge_index[:, keep_indices]
                    edge_attr_aug = edge_attr[keep_indices, :]
                else:
                    edge_index_aug = torch.empty((2, 0), dtype=torch.long)
                    edge_attr_aug = torch.empty((0, 2), dtype=torch.long)

            elif aug_type == 'subgraph':
                percent = random.uniform(0, 0.15)
                start_node = random.sample(list(range(N)), 1)[0] if N > 0 else 0
                G_aug, removed = remove_subgraph(molGraph, start_node, percent)
                for atom_idx in removed:
                    x_aug[atom_idx, :] = torch.tensor([len(ATOM_LIST), 0])

                G_edges = list(G_aug.edges)
                keep_indices = []
                for idx in range(2 * M):
                    start, end = edge_index[0, idx].item(), edge_index[1, idx].item()
                    if (start, end) in G_edges or (end, start) in G_edges:
                        keep_indices.append(idx)

                if len(keep_indices) > 0:
                    edge_index_aug = edge_index[:, keep_indices]
                    edge_attr_aug = edge_attr[keep_indices, :]
                else:
                    edge_index_aug = torch.empty((2, 0), dtype=torch.long)
                    edge_attr_aug = torch.empty((0, 2), dtype=torch.long)

            return Data(x=x_aug, edge_index=edge_index_aug, edge_attr=edge_attr_aug)

        return augment_view(), augment_view()