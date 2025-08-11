import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn as nn
from pathlib import Path
import csv, gc
import os
import datetime
import matplotlib.pyplot as plt

from torch.cuda.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup

from PacketByteDataset import PcapByteDataset
from encoder_model import ByteBertEncoder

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

def train_mlm_on_chunk(
        feature_npy_path, model, optimizer, criterion, device,
        batch_size, log_writer=None, epoch=None, 
        vis_interval=10, vis_dir=None, global_batch_loss_list=None,
        scaler=None, scheduler=None, grad_norm_list=None, chunk_name="",
        print_gpu_stats_func=None
    ):
    ds = PcapByteDataset(feature_npy_path, mlm_mode=True, vocab_size=260, mask_token_id=259)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    running_loss = 0
    step = 0
    model.train()
    batch_loss_list = []

    for batch_idx, (masked_inputs, labels) in enumerate(loader):
        if torch.cuda.is_available():
            print(f"[Batch {batch_idx+1}] 数据未迁移时GPU显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        masked_inputs, labels = masked_inputs.to(device), labels.to(device)
        if torch.cuda.is_available():
            print(f"[Batch {batch_idx+1}] 数据to(device)后GPU显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        optimizer.zero_grad()
        with autocast():
            if torch.cuda.is_available():
                print(f"[Batch {batch_idx+1}] forward前GPU显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
            outputs = model(masked_inputs)
            print(f"outputs dtype: {outputs.dtype}")
            if torch.cuda.is_available():
                print(f"[Batch {batch_idx+1}] forward后GPU显存: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
            outputs = outputs.view(-1, 260)
            labels = labels.view(-1)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()

        # 梯度范数
        global_grad_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                global_grad_norm += param_norm.item() ** 2
        global_grad_norm = global_grad_norm ** 0.5
        if grad_norm_list is not None:
            grad_norm_list.append(global_grad_norm)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item()
        batch_loss_list.append(loss.item())
        if global_batch_loss_list is not None:
            global_batch_loss_list.append(loss.item())
        step += 1
        avg_loss_so_far = running_loss / step if step else 0

        if log_writer:
            log_writer.writerow({
                "timestamp": datetime.datetime.now().isoformat(),
                "epoch": epoch+1,
                "chunk_file": chunk_name,
                "batch_index": batch_idx+1,
                "batch_loss": loss.item(),
                "avg_loss_so_far": avg_loss_so_far,
                "grad_norm": global_grad_norm
            })
        
        print(
            f"[E{epoch+1}][{chunk_name}][B{batch_idx+1}] loss={loss.item():.6f} | grad_norm={global_grad_norm:.4f}"
        )

        if (batch_idx + 1) % vis_interval == 0 or (batch_idx + 1) == len(loader):
            if vis_dir is not None:
                plt.figure(figsize=(6,4))
                plt.plot(range(1, len(batch_loss_list)+1), batch_loss_list, label=f"Epoch{epoch+1}-{chunk_name} loss")
                plt.xlabel(f'Batch (in {chunk_name})')
                plt.ylabel('Loss')
                plt.title(f'Loss - Epoch {epoch+1} - {chunk_name}')
                plt.legend()
                plt.tight_layout()
                # 防止chunk_name里有/等特殊符号
                safe_chunk_name = chunk_name.replace("/", "_").replace("\\", "_")
                fname = os.path.join(
                    vis_dir, f"loss_epoch{epoch+1}_{safe_chunk_name}_batch{batch_idx+1}.png"
                )
                plt.savefig(fname)
                plt.close()
        if torch.cuda.is_available():
            print(f"[显存监控] Epoch[{epoch+1}] Chunk[{chunk_name}] Batch[{batch_idx+1}] 显卡实际占用: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    avg_loss = running_loss / step if step else 0
    print(f"  --> Finished {chunk_name}. Avg Loss={avg_loss:.4f}")

    if log_writer:
        log_writer.writerow({
            "timestamp": datetime.datetime.now().isoformat(),
            "epoch": epoch+1,
            "chunk_file": chunk_name,
            "batch_index": -1,
            "batch_loss": "",
            "avg_loss_so_far": avg_loss,
            "grad_norm": ""
        })
    return avg_loss

def main():
    # 更彻底的"重启"显存：自动释放垃圾引用
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = ByteBertEncoder(vocab_size=260).to(device)

    optimizer = AdamW(model.parameters(), lr=5e-5)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

    data_root = 'data_preprocess/cpt_processed_data'   # 请改成你的实际预处理数据根目录
    chunk_files = get_all_chunk_files(data_root)
    EPOCHS = 10
    batch_size = 64   # 可根据显存调整

    # 估算总步数
    total_steps = 0
    for chunk_file in chunk_files:
        ds = PcapByteDataset(chunk_file, mlm_mode=True, vocab_size=260, mask_token_id=259)
        n_batches = len(torch.utils.data.DataLoader(ds, batch_size=batch_size, drop_last=False))
        total_steps += n_batches
    total_steps *= EPOCHS
    warmup_steps = int(0.1 * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = GradScaler()

    log_dir = "cpt_run/logs"
    vis_dir = "cpt_run/loss_vis"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs("model_parameters", exist_ok=True)
    log_file = os.path.join(log_dir, f"cpt_pretrain_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

    global_batch_loss_list = []
    global_grad_norm_list = []

    try:
        with open(log_file, "w", newline="") as f:
            fieldnames = ["timestamp", "epoch", "chunk_file", "batch_index", "batch_loss", "avg_loss_so_far", "grad_norm"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for epoch in range(EPOCHS):
                print(f"\n====== Epoch [{epoch+1}/{EPOCHS}] ======")

                for chunk_file in chunk_files:
                    chunk_name = Path(chunk_file).parent.parent.name + "_" + Path(chunk_file).name.replace(".npy", "")
                    print(f"Training on {chunk_name} ...")
                    # 推荐：每个chunk都清空一下缓存防泄漏
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    gc.collect()
                    # ---- 开始训练
                    train_mlm_on_chunk(
                        chunk_file, model, optimizer, criterion, device,
                        batch_size=batch_size,
                        log_writer=writer, epoch=epoch,
                        vis_interval=10, vis_dir=vis_dir,
                        global_batch_loss_list=global_batch_loss_list,
                        scaler=scaler, scheduler=scheduler,
                        grad_norm_list=global_grad_norm_list, chunk_name=chunk_name,
                        print_gpu_stats_func=None     # 已删除显存显示
                    )
                torch.save(model.state_dict(), f"model_parameters/byte_bert_ep{epoch+1}.pt")

        # 可选：全局loss和梯度曲线
        if len(global_batch_loss_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(global_batch_loss_list, label="All Batch Loss")
            plt.xlabel('Global Batch Index')
            plt.ylabel('Loss')
            plt.title('All Batch Loss during Training')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "global_batch_loss.png"))
            plt.close()
        if len(global_grad_norm_list) > 0:
            plt.figure(figsize=(10,4))
            plt.plot(global_grad_norm_list, label="Global Grad Norm")
            plt.xlabel('Global Batch Index')
            plt.ylabel('Gradient Norm')
            plt.title('All Gradient Norm during Training')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "global_grad_norm.png"))
            plt.close()

        print("All training complete!")
        print(f"Training log saved at: {log_file}")
    except RuntimeError as e:
        print("Caught error:", str(e))
        raise

if __name__ == '__main__':
    main()