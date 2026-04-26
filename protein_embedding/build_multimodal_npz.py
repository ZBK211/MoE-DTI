import os
import csv
import numpy as np


def main():
    csv_path = "protein_list.csv"
    esm2_npz_path = "../data/esm2_embeddings.npz"
    protein_3d_dir = "outputs/protein_3d_npz"
    output_npz = "outputs/multimodal_protein_embeddings.npz"

    esm2_data = np.load(esm2_npz_path, allow_pickle=True)

    protein_ids = []
    g_3d_list = []
    esm2_list = []
    fused_list = []

    missing_3d = []
    missing_esm2 = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for idx, row in enumerate(rows, start=1):
        protein_id = row["protein_id"]
        npz_path = os.path.join(protein_3d_dir, f"{protein_id}.npz")

        if not os.path.exists(npz_path):
            missing_3d.append(protein_id)
            continue

        if protein_id not in esm2_data.files:
            missing_esm2.append(protein_id)
            continue

        d3 = np.load(npz_path, allow_pickle=True)
        g_3d = d3["g_p_3d"].astype(np.float32)         # [256]
        esm2 = esm2_data[protein_id].astype(np.float32)  # [1280]

        fused = np.concatenate([g_3d, esm2], axis=0).astype(np.float32)  # [1536]

        protein_ids.append(protein_id)
        g_3d_list.append(g_3d)
        esm2_list.append(esm2)
        fused_list.append(fused)

        if idx == 1 or idx % 20 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] matched: {protein_id}")

    if len(protein_ids) == 0:
        raise RuntimeError("No matched multimodal proteins found.")

    protein_ids = np.array(protein_ids, dtype=object)
    g_3d_arr = np.stack(g_3d_list, axis=0)      # [M, 256]
    esm2_arr = np.stack(esm2_list, axis=0)      # [M, 1280]
    fused_arr = np.stack(fused_list, axis=0)    # [M, 1536]

    np.savez_compressed(
        output_npz,
        protein_ids=protein_ids,
        g_3d=g_3d_arr,
        esm2=esm2_arr,
        fused=fused_arr,
    )

    print("========================================")
    print("Multimodal NPZ saved.")
    print("output:", output_npz)
    print("num_matched:", len(protein_ids))
    print("g_3d shape :", g_3d_arr.shape)
    print("esm2 shape :", esm2_arr.shape)
    print("fused shape:", fused_arr.shape)
    print("missing_3d :", len(missing_3d))
    print("missing_esm2:", len(missing_esm2))

    if missing_3d:
        print("\nFirst 10 missing 3d:")
        print(missing_3d[:10])

    if missing_esm2:
        print("\nFirst 10 missing esm2:")
        print(missing_esm2[:10])


if __name__ == "__main__":
    main()