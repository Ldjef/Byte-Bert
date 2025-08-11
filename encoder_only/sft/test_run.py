import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import numpy as np
import os
import random, gc
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from PacketByteDataset import PcapByteDataset
from encoder_model import ByteBertEncoder

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def test_one_epoch_on_loader(loader, model, criterion, device, n_classes=3, vis_interval=20):
    model.eval()
    total_loss = 0
    total = 0
    correct = 0
    all_preds = []
    all_labels = []

    for batch_idx, (inputs, label) in enumerate(loader):
        inputs, label = inputs.to(device), label.to(device)
        logits = model(inputs)
        cls_logits = logits[:, 0, :]
        loss = criterion(cls_logits, label)
        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(cls_logits, dim=-1)
        correct += (preds == label).sum().item()
        total += inputs.size(0)
        all_preds.append(preds.cpu())
        all_labels.append(label.cpu())
        if ((batch_idx + 1) % vis_interval == 0) or (batch_idx + 1 == len(loader)):
            acc = correct / total if total else 0
            print(f"[TEST][B{batch_idx+1}] loss={loss.item():.4f} acc={acc:.4f}")

    avg_loss = total_loss / total
    avg_acc = correct / total
    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return avg_loss, avg_acc, all_preds, all_labels

def main():
    set_seed(42)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    test_feat_path = 'data_preprocess/sft_processed_data_no_chunks/test_features.npy'
    test_label_path = 'data_preprocess/sft_processed_data_no_chunks/test_labels.npy'
    n_classes = 3

    batch_size = 64

    # 构建模型（保持和训练时一致！）
    model = ByteBertEncoder(vocab_size=260, output_dim=n_classes)
    checkpoint_path = 'model_parameters/bytebert_sft_epoch1.pt'    # 换成你认为最优的SFT模型
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=True)
    print('SFT+预训练权重已加载')
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    # 加载测试集
    test_dataset = PcapByteDataset(
        x_path=test_feat_path, y_label_path=test_label_path, mlm_mode=False
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # 正式测试
    print("==== Running Test ====")
    test_loss, test_acc, all_preds, all_labels = test_one_epoch_on_loader(
        test_loader, model, criterion, device, n_classes=n_classes, vis_interval=20
    )

    print(f"\n[TEST][ALL] Avg Loss: {test_loss:.6f} | Acc: {test_acc:.4f}\n")

    # 详细分类报告与混淆矩阵
    print("Classification report:")
    print(classification_report(all_labels, all_preds, digits=4))
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[f'C{i}' for i in range(n_classes)], 
                yticklabels=[f'C{i}' for i in range(n_classes)])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig("sft_run/loss_vis/sft_test_conf_matrix.png")
    plt.show()
    print("Confusion matrix saved to sft_run/loss_vis/sft_test_conf_matrix.png")

if __name__ == '__main__':
    main()