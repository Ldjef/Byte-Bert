import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn as nn
import random, gc, os, datetime, csv
import numpy as np
import matplotlib.pyplot as plt

from torch.cuda.amp import GradScaler, autocast

from PacketByteDataset import PcapByteDataset
from encoder_model import ByteBertEncoder

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_one_epoch_on_loader(
        loader, model, optimizer, criterion, device,
        vis_interval=20, scaler=None, epoch=1
    ):
    model.train()
    total_loss = 0
    total = 0
    correct = 0
    scaler = scaler or GradScaler()
    optimizer.zero_grad()
    for batch_idx, (inputs, label) in enumerate(loader):
        inputs, label = inputs.to(device), label.to(device)
        with autocast():
            logits = model(inputs)
            cls_logits = logits[:, 0, :]  # 只用CLS位 [batch, n_class]
            loss = criterion(cls_logits, label)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(cls_logits, dim=-1)
        correct += (preds == label).sum().item()
        total += inputs.size(0)

        if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
            acc = correct / total if total else 0
            print(f"[TRAIN][E{epoch}][B{batch_idx+1}] loss={loss.item():.4f} acc={acc:.4f}")

    return total_loss / total, correct / total

def eval_one_epoch_on_loader(
        loader, model, criterion, device, vis_interval=20
    ):
    model.eval()
    total_loss = 0
    total = 0
    correct = 0
    with torch.no_grad():
        for batch_idx, (inputs, label) in enumerate(loader):
            inputs, label = inputs.to(device), label.to(device)
            logits = model(inputs)
            cls_logits = logits[:, 0, :]
            loss = criterion(cls_logits, label)

            total_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(cls_logits, dim=-1)
            correct += (preds == label).sum().item()
            total += inputs.size(0)

            if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
                acc = correct / total if total else 0
                print(f"[VAL][B{batch_idx+1}] loss={loss.item():.4f} acc={acc:.4f}")

    return total_loss / total, correct / total

def main():
    set_seed(42)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    #### SFT数据路径（直接加载train/val即可）
    train_feat_path = 'data_preprocess/sft_processed_data_no_chunks/train_features.npy'
    train_label_path = 'data_preprocess/sft_processed_data_no_chunks/train_labels.npy'
    val_feat_path = 'data_preprocess/sft_processed_data_no_chunks/val_features.npy'
    val_label_path = 'data_preprocess/sft_processed_data_no_chunks/val_labels.npy'
    n_classes = 3

    log_dir = "sft_run/logs"; os.makedirs(log_dir, exist_ok=True)
    vis_dir = "sft_run/loss_vis"; os.makedirs(vis_dir, exist_ok=True)
    model_dir = "model_parameters"; os.makedirs(model_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"sft_train_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

    #### 构建模型，并加载CPT预训练参数
    model = ByteBertEncoder(vocab_size=260, output_dim=n_classes)
    checkpoint_path = '../cpt/model_parameters_no_chunks/byte_bert_ep10.pt'
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('fc.')}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print('CPT预训练权重已加载（除了分类层）')
    print(f"Missing keys: {missing}, Unexpected keys: {unexpected}")
    model = model.to(device)

    optimizer = AdamW(model.parameters(), lr=3e-5)
    criterion = nn.CrossEntropyLoss()

    #### 数据加载（train/val直接读，不再split）
    train_dataset = PcapByteDataset(
        x_path=train_feat_path, y_label_path=train_label_path,
        mlm_mode=False
    )
    val_dataset = PcapByteDataset(
        x_path=val_feat_path, y_label_path=val_label_path,
        mlm_mode=False
    )
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    EPOCHS = 4
    scaler = GradScaler()
    train_loss_list, val_loss_list = [], []
    train_acc_list, val_acc_list = [], []

    #### SFT主循环
    with open(log_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "epoch", "phase", "avg_loss", "acc"])
        writer.writeheader()
        for epoch in range(EPOCHS):
            print(f"\n====== SFT EPOCH [{epoch+1}/{EPOCHS}] ======")
            train_loss, train_acc = train_one_epoch_on_loader(
                train_loader, model, optimizer, criterion, device,
                vis_interval=20, scaler=scaler, epoch=epoch+1
            )
            val_loss, val_acc = eval_one_epoch_on_loader(
                val_loader, model, criterion, device, vis_interval=20
            )

            train_loss_list.append(train_loss)
            val_loss_list.append(val_loss)
            train_acc_list.append(train_acc)
            val_acc_list.append(val_acc)

            writer.writerow({
                "timestamp": datetime.datetime.now().isoformat(), "epoch": epoch+1,
                "phase": "train", "avg_loss": train_loss, "acc": train_acc
            })
            writer.writerow({
                "timestamp": datetime.datetime.now().isoformat(), "epoch": epoch+1,
                "phase": "val", "avg_loss": val_loss, "acc": val_acc
            })
            f.flush()
            torch.save(model.state_dict(), os.path.join(model_dir, f"bytebert_sft_epoch{epoch+1}.pt"))

        # 曲线可视化
        if len(train_loss_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(train_loss_list, label="Train Loss")
            plt.plot(val_loss_list, label="Val Loss")
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('SFT Loss')
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "sft_loss.png")); plt.close()
        if len(train_acc_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(train_acc_list, label="Train Acc")
            plt.plot(val_acc_list, label="Val Acc")
            plt.xlabel('Epoch'); plt.ylabel('Acc')
            plt.title('SFT Acc'); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "sft_acc.png")); plt.close()
        print("All SFT training complete!")
        print(f"SFT Training log saved at: {log_file}")

if __name__ == '__main__':
    main()