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

# ==== Configuration ====
MAX_LEN = 512
NUM_WORKERS = 8
PAD_ID = 256
CLS_ID = 257
SEP_ID = 258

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
    path_str = str(pcap_path).lower()
    malicious_keywords = ['malware', 'attack', 'exploit', 'phishing', 'botnet']
    is_malicious = any(kw in path_str for kw in malicious_keywords)
    return 1 if is_malicious else 0

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process ALL PCAP files into a big npy file for ML training (not chunked)'
    )
    parser.add_argument('--input_root', type=str, default='../../../raw_data', 
                       help='Root directory containing PCAP files')
    parser.add_argument('--output_root', type=str, default='cpt_processed_data_no_chunks', 
                       help='Output directory for processed data')
    parser.add_argument('--max_len', type=int, default=MAX_LEN,
                       help='Maximum sequence length for tokenized packets')
    parser.add_argument('--num_workers', type=int, default=NUM_WORKERS,
                       help='Number of parallel workers for processing')
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    os.makedirs(output_root, exist_ok=True)
    
    # 1. 收集所有pcap文件
    all_pcap_files = []
    for sub_dir in input_root.iterdir():
        if sub_dir.is_dir():
            all_pcap_files.extend(list(sub_dir.rglob("*.pcap")))
    print(f"Found {len(all_pcap_files)} PCAP files in {input_root} (all categories and sources).")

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
    print(f"Total samples: {len(all_features)}, Malicious: {int(np.sum(all_labels))}, Normal: {len(all_labels) - int(np.sum(all_labels))}")

    # 4. 全局打乱
    perm = np.random.permutation(len(all_features))
    all_features = all_features[perm]
    all_labels = all_labels[perm]

    # 5. 保存大文件
    np.save(str(output_root / 'features.npy'), all_features)
    np.save(str(output_root / 'labels.npy'), all_labels)

    meta = {
        "total_samples": int(len(all_labels)),
        "malicious": int(np.sum(all_labels)),
        "normal": int(len(all_labels) - np.sum(all_labels)),
        "max_len": int(args.max_len),
        "features_shape": list(all_features.shape),
        "labels_shape": list(all_labels.shape),
        "sources": [str(f) for f in input_root.iterdir() if f.is_dir()]
    }
    with open(str(output_root / "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved features.npy and labels.npy to {output_root}. Metadata dumped.")