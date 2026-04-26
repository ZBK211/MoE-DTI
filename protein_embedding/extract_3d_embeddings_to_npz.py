import os
import csv
import numpy as np
import torch

from protein_graph import pdb_to_residue_graph
from protein_encoder import ProteinEncoder


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_model(device, in_dim, pretrained_path):
    model = ProteinEncoder(
        in_dim=in_dim,
        hidden_dim=256,
        proj_dim=128,
        num_layers=3,
        num_rbfs=16,
        dropout=0.1
    ).to(device)

    state_dict = torch.load(pretrained_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def extract_single_3d_embedding(model, pdb_path, chain_id, protein_id, spatial_cutoff, device):
    data = pdb_to_residue_graph(
        pdb_path=pdb_path,
        chain_id=chain_id,
        spatial_cutoff=spatial_cutoff,
        protein_id=protein_id
    )
    data = data.to(device)

    with torch.no_grad():
        out = model(data)

    result = {
        "protein_id": protein_id,
        "chain_id": chain_id,
        "residue_names": np.array(data.residue_names, dtype=object),
        "residue_indices": np.array(data.residue_indices, dtype=np.int32),
        "Z_p": out["Z_p"].detach().cpu().numpy().astype(np.float32),      # [N, 256]
        "g_p_3d": out["g_p"].detach().cpu().squeeze(0).numpy().astype(np.float32),  # [256]
    }
    return result


def save_single_npz(result, save_path):
    np.savez_compressed(
        save_path,
        protein_id=np.array(result["protein_id"], dtype=object),
        chain_id=np.array(result["chain_id"], dtype=object),
        residue_names=result["residue_names"],
        residue_indices=result["residue_indices"],
        Z_p=result["Z_p"],
        g_p_3d=result["g_p_3d"],
    )


def main():
    csv_path = "protein_list.csv"
    pretrained_path = "protein_encoder_pretrained.pt"
    save_dir = "protein_3d_npz"
    spatial_cutoff = 8.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ensure_dir(save_dir)

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Loaded {len(rows)} entries from {csv_path}")

    first = rows[0]
    first_data = pdb_to_residue_graph(
        pdb_path=first["pdb_path"],
        chain_id=first["chain_id"],
        spatial_cutoff=spatial_cutoff,
        protein_id=first["protein_id"]
    )
    in_dim = first_data.x.size(-1)

    model = load_model(device, in_dim, pretrained_path)
    print(f"Loaded pretrained model from: {pretrained_path}")

    success, failed = 0, 0

    for idx, row in enumerate(rows, start=1):
        pdb_path = row["pdb_path"]
        chain_id = row["chain_id"]
        protein_id = row["protein_id"]

        save_path = os.path.join(save_dir, f"{protein_id}.npz")

        try:
            result = extract_single_3d_embedding(
                model=model,
                pdb_path=pdb_path,
                chain_id=chain_id,
                protein_id=protein_id,
                spatial_cutoff=spatial_cutoff,
                device=device
            )
            save_single_npz(result, save_path)
            success += 1

            if idx == 1 or idx % 20 == 0 or idx == len(rows):
                print(
                    f"[{idx}/{len(rows)}] OK: {protein_id} | "
                    f"Z_p={result['Z_p'].shape}, g_p_3d={result['g_p_3d'].shape}"
                )

        except Exception as e:
            failed += 1
            print(f"[{idx}/{len(rows)}] FAILED: {protein_id} | {e}")

    print("========================================")
    print("3D extraction finished.")
    print("success:", success)
    print("failed :", failed)
    print("save_dir:", save_dir)


if __name__ == "__main__":
    main()