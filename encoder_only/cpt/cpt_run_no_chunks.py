import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
import torch.nn as nn
import numpy as np
import csv, gc
import os
import datetime
import matplotlib.pyplot as plt
import random

from torch.cuda.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup

from PacketByteDataset import PcapByteDataset
from encoder_model import ByteBertEncoder

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_train_val(ds, val_ratio=0.1):
    total_len = len(ds)
    val_len = int(total_len * val_ratio)
    train_len = total_len - val_len
    train_ds, val_ds = random_split(ds, lengths=[train_len, val_len])
    return train_ds, val_ds

def train_one_epoch_on_loader(
    loader, model, optimizer, criterion, device,
    vis_interval=20, global_batch_loss_list=None,
    scaler=None, scheduler=None, grad_norm_list=None,
    accumulation_steps=1
):
    model.train()
    running_loss = 0
    step = 0
    optimizer.zero_grad()
    for batch_idx, (masked_inputs, labels) in enumerate(loader):
        masked_inputs, labels = masked_inputs.to(device), labels.to(device)
        with autocast():
            outputs = model(masked_inputs)
            outputs = outputs.view(-1, 260)
            labels = labels.view(-1)
            loss = criterion(outputs, labels) / accumulation_steps

        scaler.scale(loss).backward()
        accumulate_cond = ((batch_idx + 1) % accumulation_steps == 0) or ((batch_idx + 1) == len(loader))
        global_grad_norm = None
        if accumulate_cond:
            scaler.unscale_(optimizer)
            global_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
            if grad_norm_list is not None:
                grad_norm_list.append(global_grad_norm)
        running_loss += loss.item() * accumulation_steps
        if global_batch_loss_list is not None:
            global_batch_loss_list.append(loss.item() * accumulation_steps)
        step += 1
        if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
            print(f"[TRAIN-batch][B{batch_idx+1}] loss={loss.item() * accumulation_steps:.6f}")
    avg_loss = running_loss / step if step else 0
    return avg_loss

def eval_one_epoch_on_loader(
    loader, model, criterion, device, vis_interval=20
):
    model.eval()
    running_loss = 0
    step = 0
    total_samples = 0
    with torch.no_grad():
        for batch_idx, (masked_inputs, labels) in enumerate(loader):
            masked_inputs, labels = masked_inputs.to(device), labels.to(device)
            outputs = model(masked_inputs)
            outputs = outputs.view(-1, 260)
            labels = labels.view(-1)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * masked_inputs.size(0)
            total_samples += masked_inputs.size(0)
            step += 1
            if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
                print(f"[VAL-batch][B{batch_idx+1}] loss={loss.item():.6f}")
    avg_loss = running_loss / total_samples if total_samples else 0
    print(f"[VAL][ALL] Avg Loss={avg_loss:.4f}")
    return running_loss, total_samples  # loss和样本总个数

def main():
    set_seed(42)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # ===== 使用单一的全数据 npy 文件路径 =====
    npy_file = 'data_preprocess/cpt_processed_data_no_chunks/features.npy'

    EPOCHS = 10
    batch_size = 64

    log_dir = "cpt_run_no_chunks/logs"
    vis_dir = "cpt_run_no_chunks/loss_vis"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs("model_parameters_no_chunks", exist_ok=True)
    log_file = os.path.join(log_dir, f"cpt_pretrain_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

    # ===== 只创建一次 DataSet，然后split即可 =====
    dataset = PcapByteDataset(npy_file, mlm_mode=True, vocab_size=260, mask_token_id=259)
    train_ds, val_ds = split_train_val(dataset, val_ratio=0.1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = ByteBertEncoder(vocab_size=260).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    scaler = GradScaler()

    # ===== 估算总step，用于scheduler（train set的batch数*epoch数） =====
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    global_train_loss_list = []
    global_val_loss_list = []
    global_grad_norm_list = []

    try:
        with open(log_file, "w", newline="") as f:
            fieldnames = ["timestamp", "epoch", "phase", "avg_loss"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for epoch in range(EPOCHS):
                print(f"\n====== Epoch [{epoch+1}/{EPOCHS}] ======")

                # Train
                avg_train_loss = train_one_epoch_on_loader(
                    train_loader, model, optimizer, criterion, device,
                    vis_interval=20, scaler=scaler, scheduler=scheduler,
                    grad_norm_list=global_grad_norm_list
                )
                global_train_loss_list.append(avg_train_loss)
                writer.writerow({
                    "timestamp": datetime.datetime.now().isoformat(),
                    "epoch": epoch+1,
                    "phase": "train",
                    "avg_loss": avg_train_loss
                })

                # Val
                val_loss_sum, val_sample_sum = eval_one_epoch_on_loader(
                    val_loader, model, criterion, device,
                    vis_interval=20
                )
                avg_val_loss = val_loss_sum / val_sample_sum if val_sample_sum else 0
                global_val_loss_list.append(avg_val_loss)
                writer.writerow({
                    "timestamp": datetime.datetime.now().isoformat(),
                    "epoch": epoch+1,
                    "phase": "val",
                    "avg_loss": avg_val_loss
                })
                f.flush()

                torch.save(model.state_dict(), f"model_parameters_no_chunks/byte_bert_ep{epoch+1}.pt")

        if len(global_train_loss_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(global_train_loss_list, label="Train Avg Loss")
            plt.xlabel('Epoch')
            plt.ylabel('Avg Loss')
            plt.title('Training Avg Loss')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "train_avg_loss.png"))
            plt.close()
        if len(global_val_loss_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(global_val_loss_list, label="Val Avg Loss")
            plt.xlabel('Epoch')
            plt.ylabel('Avg Loss')
            plt.title('Validation Avg Loss')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "val_avg_loss.png"))
            plt.close()
        print("All training complete!")
        print(f"Training log saved at: {log_file}")
    except RuntimeError as e:
        print("Caught error:", str(e))
        raise

if __name__ == '__main__':
    main()