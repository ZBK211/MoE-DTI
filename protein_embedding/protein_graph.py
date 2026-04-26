import os
import math
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch_geometric.data import Data
from Bio.PDB import PDBParser

# 20种标准氨基酸
AA_LIST = [
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL"
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# 一些简单理化属性，可后续扩展
# [hydrophobic, polar, positive, negative, aromatic, small]
AA_PROPERTY = {
    "ALA": [1, 0, 0, 0, 0, 1],
    "ARG": [0, 1, 1, 0, 0, 0],
    "ASN": [0, 1, 0, 0, 0, 0],
    "ASP": [0, 1, 0, 1, 0, 0],
    "CYS": [1, 1, 0, 0, 0, 1],
    "GLN": [0, 1, 0, 0, 0, 0],
    "GLU": [0, 1, 0, 1, 0, 0],
    "GLY": [0, 0, 0, 0, 0, 1],
    "HIS": [0, 1, 1, 0, 1, 0],
    "ILE": [1, 0, 0, 0, 0, 0],
    "LEU": [1, 0, 0, 0, 0, 0],
    "LYS": [0, 1, 1, 0, 0, 0],
    "MET": [1, 0, 0, 0, 0, 0],
    "PHE": [1, 0, 0, 0, 1, 0],
    "PRO": [1, 0, 0, 0, 0, 0],
    "SER": [0, 1, 0, 0, 0, 1],
    "THR": [0, 1, 0, 0, 0, 1],
    "TRP": [1, 0, 0, 0, 1, 0],
    "TYR": [1, 1, 0, 0, 1, 0],
    "VAL": [1, 0, 0, 0, 0, 1],
}


def one_hot_aa(resname: str) -> List[float]:
    vec = [0.0] * (len(AA_LIST) + 1)  # +1 for unknown
    if resname in AA_TO_IDX:
        vec[AA_TO_IDX[resname]] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def residue_feature(resname: str, seq_pos: float) -> np.ndarray:
    aa_one_hot = one_hot_aa(resname)
    aa_prop = AA_PROPERTY.get(resname, [0.0] * 6)
    feat = aa_one_hot + aa_prop + [seq_pos]
    return np.asarray(feat, dtype=np.float32)


def is_standard_residue(residue) -> bool:
    # residue.id[0] == ' ' 表示标准残基
    return residue.id[0] == " "


def extract_chain_residues(pdb_path: str, chain_id: str):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)

    model = next(structure.get_models())
    if chain_id not in model:
        raise ValueError(f"Chain {chain_id} not found in {pdb_path}")

    chain = model[chain_id]
    valid_residues = []

    for residue in chain:
        if not is_standard_residue(residue):
            continue
        resname = residue.get_resname()
        if "CA" not in residue:
            continue
        ca = residue["CA"].get_coord().astype(np.float32)
        valid_residues.append({
            "resname": resname,
            "resseq": residue.id[1],
            "icode": residue.id[2].strip() if residue.id[2] != " " else "",
            "ca": ca
        })

    if len(valid_residues) == 0:
        raise ValueError(f"No valid residues with CA found in chain {chain_id} of {pdb_path}")

    return valid_residues


def build_seq_edges(num_nodes: int) -> torch.Tensor:
    edges = []
    for i in range(num_nodes - 1):
        edges.append([i, i + 1])
        edges.append([i + 1, i])
    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def build_spatial_edges(pos: np.ndarray, cutoff: float = 8.0) -> torch.Tensor:
    num_nodes = pos.shape[0]
    edges = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                continue
            dist = np.linalg.norm(pos[i] - pos[j])
            if dist < cutoff:
                edges.append([i, j])

    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def pdb_to_residue_graph(
    pdb_path: str,
    chain_id: str,
    spatial_cutoff: float = 8.0,
    protein_id: Optional[str] = None
) -> Data:
    residues = extract_chain_residues(pdb_path, chain_id)
    num_nodes = len(residues)

    pos = np.stack([r["ca"] for r in residues], axis=0)  # [N, 3]

    x_list = []
    residue_names = []
    residue_indices = []

    for i, r in enumerate(residues):
        seq_pos = i / max(1, num_nodes - 1)
        feat = residue_feature(r["resname"], seq_pos)
        x_list.append(feat)
        residue_names.append(r["resname"])
        residue_indices.append(r["resseq"])

    x = torch.tensor(np.stack(x_list, axis=0), dtype=torch.float32)
    pos = torch.tensor(pos, dtype=torch.float32)

    edge_index_seq = build_seq_edges(num_nodes)
    edge_index_spatial = build_spatial_edges(pos.numpy(), cutoff=spatial_cutoff)

    data = Data(
        x=x,
        pos=pos,
        edge_index_seq=edge_index_seq,
        edge_index_spatial=edge_index_spatial
    )

    data.num_nodes = num_nodes
    data.chain_id = chain_id
    data.protein_id = protein_id if protein_id is not None else os.path.basename(pdb_path)
    data.residue_names = residue_names
    data.residue_indices = residue_indices
    return data


if __name__ == "__main__":
    # 示例
    pdb_path = "example.pdb"
    chain_id = "A"
    if os.path.exists(pdb_path):
        data = pdb_to_residue_graph(pdb_path, chain_id)
        print(data)
        print("x:", data.x.shape)
        print("pos:", data.pos.shape)
        print("edge_index_seq:", data.edge_index_seq.shape)
        print("edge_index_spatial:", data.edge_index_spatial.shape)