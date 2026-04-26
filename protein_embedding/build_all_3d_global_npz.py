import os
import csv
import numpy as np


def main():
    csv_path = "protein_list.csv"
    protein_3d_dir = "protein_3d_npz"
    output_npz = "all_3d_global_embeddings.npz"

    protein_ids = []
    g_3d_list = []
    missing_files = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Loaded {len(rows)} entries from {csv_path}")

    for idx, row in enumerate(rows, start=1):
        protein_id = row["protein_id"]
        npz_path = os.path.join(protein_3d_dir, f"{protein_id}.npz")

        if not os.path.exists(npz_path):
            missing_files.append(protein_id)
            continue

        data = np.load(npz_path, allow_pickle=True)
        g_3d = data["g_p_3d"].astype(np.float32)   # [256]

        protein_ids.append(protein_id)
        g_3d_list.append(g_3d)

        if idx == 1 or idx % 20 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] loaded: {protein_id}")

    if len(protein_ids) == 0:
        raise RuntimeError("No valid 3D embedding files found.")

    protein_ids = np.array(protein_ids, dtype=object)
    g_3d_arr = np.stack(g_3d_list, axis=0)   # [M, 256]

    np.savez_compressed(
        output_npz,
        protein_ids=protein_ids,
        g_3d=g_3d_arr
    )

    print("========================================")
    print("All 3D global NPZ saved.")
    print("output:", output_npz)
    print("num_proteins:", len(protein_ids))
    print("g_3d shape :", g_3d_arr.shape)
    print("missing_files:", len(missing_files))

    if missing_files:
        print("\nFirst 10 missing files:")
        print(missing_files[:10])


if __name__ == "__main__":
    main()