import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn as nn
from pathlib import Path
import csv, gc
import os
import datetime
import matplotlib.pyplot as plt
import random
import numpy as np

from torch.utils.data import random_split
from torch.cuda.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup

from PacketByteDataset import PcapByteDataset
from encoder_model import ByteBertEncoder

# 该训练代码是运行分chunks的版本

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_all_chunk_files(root_dir):
    """搜索所有chunked feature npy文件的路径列表"""
    chunk_files = []
    data_root = Path(root_dir)
    for dirpath in data_root.glob("*"):
        chunk_dir = dirpath / "chunks"
        if not chunk_dir.exists():
            continue
        for npy_file in chunk_dir.glob("features_*.npy"):
            chunk_files.append(str(npy_file))
    return chunk_files

def split_train_val(ds, val_ratio=0.1):
    total_len = len(ds)
    val_len = int(total_len * val_ratio)
    train_len = total_len - val_len
    train_ds, val_ds = random_split(ds, lengths=[train_len, val_len])
    return train_ds, val_ds

def train_one_epoch_on_loader(
        loader, model, optimizer, criterion, device,
        batch_size, log_writer=None, epoch=None,
        vis_interval=20, vis_dir=None, global_batch_loss_list=None,
        scaler=None, scheduler=None, grad_norm_list=None,
        chunk_name="", accumulation_steps=1
    ):
    model.train()
    running_loss = 0
    step = 0
    batch_loss_list = []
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
        batch_loss_list.append(loss.item() * accumulation_steps)
        if global_batch_loss_list is not None:
            global_batch_loss_list.append(loss.item() * accumulation_steps)
        step += 1

        # 每20个batch打印loss
        if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
            print(f"[TRAIN-batch][{chunk_name}][B{batch_idx+1}] loss={loss.item() * accumulation_steps:.6f}")

    avg_loss = running_loss / step if step else 0
    return avg_loss

def eval_one_epoch_on_loader(
        loader, model, criterion, device, chunk_name="", record_losses=None, vis_interval=20
    ):
    model.eval()
    running_loss = 0
    step = 0
    batch_losses = []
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
            batch_losses.append(loss.item())
            step += 1

            # 每20/vis_interval个batch输出一次loss
            if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
                print(f"[VAL-batch][{chunk_name}][B{batch_idx+1}] loss={loss.item():.6f}")
            if record_losses is not None:
                record_losses.append(loss.item())
    avg_loss = running_loss / total_samples if total_samples else 0
    print(f"[VAL][{chunk_name}] Avg Loss={avg_loss:.4f}")
    return running_loss, total_samples  # 返回loss累加和样本总个数

def log_batch(log_writer, note_dict):
    """记录一条日志（log_writer允许为None）"""
    if log_writer is not None:
        log_writer.writerow(note_dict)
        
def batch_message(epoch, chunk_name, batch_idx, loss, grad_norm=None):
    msg = f"[E{epoch+1}][{chunk_name}][B{batch_idx+1}] loss={loss:.6f}"
    if grad_norm is not None:
        msg += f" | grad_norm={grad_norm:.4f}"
    print(msg)

def main():
    set_seed(42)  # 保证划分/loader顺序可复现

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = ByteBertEncoder(vocab_size=260).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

    data_root = 'data_preprocess/cpt_processed_data'
    chunk_files = get_all_chunk_files(data_root)
    EPOCHS = 10
    batch_size = 64

    log_dir = "cpt_run/logs"
    vis_dir = "cpt_run/loss_vis"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs("model_parameters", exist_ok=True)
    log_file = os.path.join(log_dir, f"cpt_pretrain_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

    scaler = GradScaler()
    global_train_loss_list = []
    global_val_loss_list = []
    global_grad_norm_list = []

    # 估算scheduler步数
    total_steps = 0
    for chunk_file in chunk_files:
        ds = PcapByteDataset(chunk_file, mlm_mode=True, vocab_size=260, mask_token_id=259)
        train_ds, _ = split_train_val(ds, val_ratio=0.1)
        n_batches = len(torch.utils.data.DataLoader(train_ds, batch_size=batch_size, drop_last=False))
        total_steps += n_batches
    total_steps *= EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    try:
        with open(log_file, "w", newline="") as f:
            fieldnames = ["timestamp", "epoch", "chunk_file", "phase", "avg_loss"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for epoch in range(EPOCHS):
                print(f"\n====== Epoch [{epoch+1}/{EPOCHS}] ======")
                global_val_total_loss = 0
                global_val_total_samples = 0

                for chunk_file in chunk_files:
                    chunk_name = Path(chunk_file).parent.parent.name + "_" + Path(chunk_file).name.replace(".npy", "")
                    print(f">>> Processing {chunk_name} ...")
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    gc.collect()

                    ds = PcapByteDataset(chunk_file, mlm_mode=True, vocab_size=260, mask_token_id=259)
                    train_ds, val_ds = split_train_val(ds, val_ratio=0.1)
                    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
                    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, drop_last=False)

                    # 训练
                    avg_train_loss = train_one_epoch_on_loader(
                        train_loader, model, optimizer, criterion, device,
                        batch_size=batch_size,  # 加上这一行
                        vis_interval=20, scaler=scaler, scheduler=scheduler,
                        grad_norm_list=global_grad_norm_list,
                        chunk_name=chunk_name
                    )
                    global_train_loss_list.append(avg_train_loss)

                    # 验证
                    val_loss_sum, val_sample_sum = eval_one_epoch_on_loader(
                        val_loader, model, criterion, device,
                        chunk_name=chunk_name, vis_interval=20
                    )
                    global_val_total_loss += val_loss_sum
                    global_val_total_samples += val_sample_sum

                    # 记录日志
                    writer.writerow({
                        "timestamp": datetime.datetime.now().isoformat(),
                        "epoch": epoch+1,
                        "chunk_file": chunk_name,
                        "phase": "train",
                        "avg_loss": avg_train_loss
                    })
                    avg_val_loss = val_loss_sum / val_sample_sum if val_sample_sum else 0
                    writer.writerow({
                        "timestamp": datetime.datetime.now().isoformat(),
                        "epoch": epoch+1,
                        "chunk_file": chunk_name,
                        "phase": "val",
                        "avg_loss": avg_val_loss
                    })
                    f.flush()

                # epoch结束输出全体验证集平均loss
                epoch_val_loss = global_val_total_loss / global_val_total_samples if global_val_total_samples else 0
                print(f"[VAL][ALL CHUNKS][EPOCH {epoch+1}] Full Validation Loss: {epoch_val_loss:.6f}")
                global_val_loss_list.append(epoch_val_loss)
                torch.save(model.state_dict(), f"model_parameters/byte_bert_ep{epoch+1}.pt")

        # 画全训练loss（chunk级，每轮train写入一次）
        if len(global_train_loss_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(global_train_loss_list, label="Train Chunk Avg Loss")
            plt.xlabel('Chunk')
            plt.ylabel('Avg Loss')
            plt.title('Training Avg Loss Per Chunk')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "all_train_chunk_avg_loss.png"))
            plt.close()
        if len(global_val_loss_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(global_val_loss_list, label="Val Global Avg Loss (Per Epoch)")
            plt.xlabel('Epoch')
            plt.ylabel('Avg Loss')
            plt.title('Validation Loss per Epoch (Aggregated All Chunks)')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "all_val_epoch_avg_loss.png"))
            plt.close()
        print("All training complete!")
        print(f"Training log saved at: {log_file}")
    except RuntimeError as e:
        print("Caught error:", str(e))
        raise

if __name__ == '__main__':
    main()