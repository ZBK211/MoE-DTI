import time
import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch

from protein_dataset import ProteinDataset
from protein_encoder import ProteinEncoder
from contrastive_utils import augment_protein_graph, info_nce_loss


def main():
    csv_path = "protein_list.csv"
    batch_size = 4
    epochs = 10
    lr = 3e-4
    weight_decay = 1e-5
    spatial_cutoff = 8.0
    temperature = 0.2
    save_path = "protein_encoder_pretrained.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("========================================")
    print("Start Contrastive Pretraining")
    print("========================================")
    print("device:", device)
    print("csv_path:", csv_path)
    print("batch_size:", batch_size)
    print("epochs:", epochs)
    print("lr:", lr)
    print("weight_decay:", weight_decay)
    print("spatial_cutoff:", spatial_cutoff)
    print("temperature:", temperature)
    print("save_path:", save_path)

    dataset = ProteinDataset(csv_path=csv_path, spatial_cutoff=spatial_cutoff)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    sample = dataset[0]
    in_dim = sample.x.size(-1)

    print("\nDataset ready.")
    print("num_samples:", len(dataset))
    print("num_batches_per_epoch:", len(loader))
    print("sample protein_id:", sample.protein_id)
    print("sample chain_id:", sample.chain_id)
    print("sample num_nodes:", sample.num_nodes)
    print("sample x shape:", sample.x.shape)
    print("sample pos shape:", sample.pos.shape)

    model = ProteinEncoder(
        in_dim=in_dim,
        hidden_dim=256,
        proj_dim=128,
        num_layers=3,
        num_rbfs=16,
        dropout=0.1
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    loss_history = []

    print("\nModel initialized.")
    print("input_dim:", in_dim)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = 0
        epoch_start_time = time.time()

        print("\n----------------------------------------")
        print(f"Epoch {epoch:03d}/{epochs:03d} started")

        for batch_idx, batch in enumerate(loader, start=1):
            batch_start_time = time.time()

            # 原始 batch 保持在 CPU，上面做增强，避免 GPU 显存占用过大
            data_list = batch.to_data_list()

            should_print = (
                batch_idx == 1
                or batch_idx % 10 == 0
                or batch_idx == len(loader)
            )
            if should_print:
                print(
                    f"[Epoch {epoch:03d} | Batch {batch_idx:03d}/{len(loader):03d}] "
                    f"num_graphs={len(data_list)}"
                )

            view1_list = []
            view2_list = []

            for data in data_list:
                v1 = augment_protein_graph(data)
                v2 = augment_protein_graph(data)
                view1_list.append(v1)
                view2_list.append(v2)

            # 只把增强后的两个 batch 放到 GPU
            view1_batch = Batch.from_data_list(view1_list).to(device)
            view2_batch = Batch.from_data_list(view2_list).to(device)

            out1 = model(view1_batch)
            out2 = model(view2_batch)

            s1 = out1["s_p"]   # [B, 128]
            s2 = out2["s_p"]   # [B, 128]

            loss = info_nce_loss(s1, s2, temperature=temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if should_print:
                batch_time = time.time() - batch_start_time
                print(
                    f"[Epoch {epoch:03d} | Batch {batch_idx:03d}/{len(loader):03d}] "
                    f"loss={loss.item():.6f}, time={batch_time:.2f}s"
                )

            # 及时释放中间变量，减轻显存压力
            del view1_batch, view2_batch, out1, out2, s1, s2, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()

        avg_loss = total_loss / max(1, num_batches)
        loss_history.append(avg_loss)
        epoch_time = time.time() - epoch_start_time

        print(f"Epoch {epoch:03d} finished | avg_loss = {avg_loss:.6f} | time = {epoch_time:.2f}s")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to: {save_path}")

    print("\n========================================")
    print("Pretraining finished.")
    print("Best loss:", best_loss)
    print("Loss history:", [round(x, 6) for x in loss_history])
    print("========================================")


if __name__ == "__main__":
    main()