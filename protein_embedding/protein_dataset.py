import csv
import os
from torch.utils.data import Dataset

from protein_graph import pdb_to_residue_graph


class ProteinDataset(Dataset):
    def __init__(self, csv_path, spatial_cutoff=8.0):
        """
        Args:
            csv_path: protein_list.csv 路径
            spatial_cutoff: 构建空间边时的距离阈值
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        self.samples = []
        self.spatial_cutoff = spatial_cutoff

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pdb_path = row["pdb_path"].strip()
                chain_id = row["chain_id"].strip()
                protein_id = row["protein_id"].strip()

                self.samples.append({
                    "pdb_path": pdb_path,
                    "chain_id": chain_id,
                    "protein_id": protein_id
                })

        print(f"Loaded {len(self.samples)} protein entries from {csv_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        data = pdb_to_residue_graph(
            pdb_path=sample["pdb_path"],
            chain_id=sample["chain_id"],
            spatial_cutoff=self.spatial_cutoff,
            protein_id=sample["protein_id"]
        )

        return data