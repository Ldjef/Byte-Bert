import os
import argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import json
from scapy.all import RawPcapReader
from scapy.layers.inet import IP
from scapy.layers.l2 import Ether
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ==== Configuration ====
MAX_LEN = 512
NUM_WORKERS = 8
PAD_ID = 256
CLS_ID = 257
SEP_ID = 258

def train_val_test_split(features, labels, test_size=0.15, val_size=0.15, random_state=42):
    """
    划分数据集为train/val/test三部分
    返回: (train_features, val_features, test_features, train_labels, val_labels, test_labels)
    """
    # 先划分test
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        features, labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state
    )
    # 再从剩余部分划分val
    val_size_relative = val_size / (1 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval,
        test_size=val_size_relative,
        stratify=y_trainval,
        random_state=random_state
    )
    return x_train, x_val, x_test, y_train, y_val, y_test

def packet_payload_bytes(pkt_data):
    try:
        pkt = Ether(pkt_data)
        if IP in pkt:
            ip_pkt = pkt[IP]
            return bytes(ip_pkt)
        else:
            return bytes(pkt.payload)
    except Exception:
        return b''

def process_single_pcap_concat(pcap_path, max_len):
    features = []
    current_seq = []
    current_len = 0
    try:
        with RawPcapReader(str(pcap_path)) as pcap_reader:
            for pkt_data, _ in pcap_reader:
                try:
                    pkt_bytes = packet_payload_bytes(pkt_data)
                    if not pkt_bytes:
                        continue
                    pkt_bytes = pkt_bytes[:max_len-2] if len(pkt_bytes) > max_len-2 else pkt_bytes
                    need_space = 1 + len(pkt_bytes) + 1
                    if current_len + need_space > max_len:
                        if current_len > 0:
                            seq_arr = np.full(max_len, PAD_ID, dtype=np.uint8)
                            seq_arr[:current_len] = current_seq[:current_len]
                            features.append(seq_arr)
                        current_seq = [CLS_ID]
                        current_len = 1
                    current_seq.extend(np.frombuffer(pkt_bytes, dtype=np.uint8))
                    current_seq.append(SEP_ID)
                    current_len += len(pkt_bytes) + 1
                except Exception:
                    continue
        if current_len > 1:
            seq_arr = np.full(max_len, PAD_ID, dtype=np.uint8)
            seq_arr[:min(current_len, max_len)] = current_seq[:max_len]
            features.append(seq_arr)
    except Exception:
        pass
    return np.stack(features) if features else None

def extract_label_from_path(pcap_path):
    """自定义标签：facebook_chat=1, hangout=2，其它=0"""
    path_str = str(pcap_path).lower()
    if "vpn_hangouts_audio2" in path_str:
        return 1
    elif "vpn_hangouts_chat1a" in path_str:
        return 2
    else:
        return 0

def save_dataset(output_path, features, labels, split_name):
    """保存划分后的数据集"""
    np.save(str(output_path / f'{split_name}_features.npy'), features)
    np.save(str(output_path / f'{split_name}_labels.npy'), labels)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process PCAP files and split into train/val/test datasets'
    )
    parser.add_argument('--input_root', type=str, default='../../../test_run_raw_data/', 
                       help='Root directory containing PCAP files')
    parser.add_argument('--output_root', type=str, default='sft_processed_data_no_chunks', 
                       help='Output directory for processed data')
    parser.add_argument('--max_len', type=int, default=MAX_LEN,
                       help='Maximum sequence length for tokenized packets')
    parser.add_argument('--num_workers', type=int, default=NUM_WORKERS,
                       help='Number of parallel workers for processing')
    parser.add_argument('--test_size', type=float, default=0.15,
                       help='Percentage of data to use for testing')
    parser.add_argument('--val_size', type=float, default=0.15,
                       help='Percentage of data to use for validation')
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    os.makedirs(output_root, exist_ok=True)

    # 1. 收集所有pcap文件
    all_pcap_files = []
    for sub_dir in input_root.iterdir():
        if sub_dir.is_dir():
            all_pcap_files.extend(list(sub_dir.rglob("*.pcap")))
    print(f"Found {len(all_pcap_files)} PCAP files in {input_root}")

    # 2. 多进程提取全部features
    with Pool(args.num_workers) as pool:
        all_features_list = list(tqdm(
            pool.starmap(process_single_pcap_concat, [(f, args.max_len) for f in all_pcap_files]),
            total=len(all_pcap_files),
            desc="Processing All PCAPs"
        ))

    # 3. 合并、生成labels
    all_features = []
    all_labels = []
    for pcap_path, feats in zip(all_pcap_files, all_features_list):
        if feats is None or len(feats) == 0:
            continue
        label = extract_label_from_path(pcap_path)
        all_features.append(feats)
        all_labels.extend([label] * len(feats))
    if not all_features:
        print('No valid features found, abort...')
        exit(1)
    all_features = np.concatenate(all_features)
    all_labels = np.array(all_labels, dtype=np.uint8)
    
    # 打印类别分布
    print(f"\nClass distribution before splitting:")
    print(f"Total samples: {len(all_features)}")
    print(f"facebook_chat (1): {np.sum(all_labels==1)}")
    print(f"hangout (2): {np.sum(all_labels==2)}")
    print(f"Other (0): {np.sum(all_labels==0)}")

    # 4. 全局打乱
    print("\nShuffling dataset...")
    perm = np.random.permutation(len(all_features))
    all_features = all_features[perm]
    all_labels = all_labels[perm]

    # 5. 划分数据集
    print(f"\nSplitting dataset (train: {1-args.test_size-args.val_size:.0%}, val: {args.val_size:.0%}, test: {args.test_size:.0%})...")
    train_feats, val_feats, test_feats, train_labels, val_labels, test_labels = train_val_test_split(
        all_features, all_labels,
        test_size=args.test_size,
        val_size=args.val_size
    )

    # 6. 保存划分后的数据集
    print("\nSaving split datasets...")
    save_dataset(output_root, train_feats, train_labels, "train")
    save_dataset(output_root, val_feats, val_labels, "val")
    save_dataset(output_root, test_feats, test_labels, "test")

    # 7. 保存元数据
    meta = {
        "total_samples": len(all_labels),
        "train_samples": len(train_labels),
        "val_samples": len(val_labels),
        "test_samples": len(test_labels),
        "class_distribution": {
            "train": {
                "facebook_chat": int(np.sum(train_labels == 1)),
                "hangout": int(np.sum(train_labels == 2)),
                "other": int(np.sum(train_labels == 0))
            },
            "val": {
                "facebook_chat": int(np.sum(val_labels == 1)),
                "hangout": int(np.sum(val_labels == 2)),
                "other": int(np.sum(val_labels == 0))
            },
            "test": {
                "facebook_chat": int(np.sum(test_labels == 1)),
                "hangout": int(np.sum(test_labels == 2)),
                "other": int(np.sum(test_labels == 0))
            }
        },
        "max_len": args.max_len,
        "features_shape": list(all_features.shape),
        "labels_shape": list(all_labels.shape),
        "sources": [str(f) for f in input_root.iterdir() if f.is_dir()]
    }
    
    with open(str(output_root / "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    print("\nDone!")
    print(f"Saved datasets to {output_root}")
    print(f"Train: {len(train_labels)} samples")
    print(f"Validation: {len(val_labels)} samples")
    print(f"Test: {len(test_labels)} samples")