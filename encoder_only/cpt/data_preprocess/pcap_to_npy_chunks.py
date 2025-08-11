import os
import argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import json
from scapy.all import RawPcapReader
from scapy.layers.inet import IP, UDP, TCP
from scapy.layers.l2 import Ether
from tqdm import tqdm

# ==== Configuration ====
MAX_LEN = 512
NUM_WORKERS = 8
CHUNK_SIZE = 10000  # Number of samples per chunk file

PAD_ID = 256
CLS_ID = 257
SEP_ID = 258

# === Packet to feature conversion ===
def packet_to_feature(pkt_data, max_len):
    try:
        pkt = Ether(pkt_data)
        content_bytes = b''

        if IP in pkt:
            # 保留完整的IP头+L4头+payload
            ip_pkt = pkt[IP]
            content_bytes = bytes(ip_pkt)
        else:
            # 非IP包（如ARP等），直接保留Ether负载
            content_bytes = bytes(pkt.payload)

        avail_len = max_len - 2  # 留给CLS/SEP
        truncated = content_bytes[:avail_len]

        feature = np.full(max_len, PAD_ID, dtype=np.uint8)
        feature[0] = CLS_ID
        if len(truncated) > 0:
            feature[1:1+len(truncated)] = np.frombuffer(truncated, dtype=np.uint8)
        feature[1+len(truncated)] = SEP_ID

        print(f"feature bytes ({len(truncated)} content bytes): CLS({CLS_ID}), "
              f"content(hex)={truncated[:16].hex()}... (truncated)" if len(truncated)>16 else f"{truncated.hex()}",
              f"SEP({SEP_ID}), PAD*{max_len-2-len(truncated)}" if len(truncated)<(max_len-2) else "no padding")
        
        return feature
    except Exception as e:
        return None
    
def packet_payload_bytes(pkt_data):
    # 返回数据包有效内容字节流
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
    n_pkts_packed = 0
    
    try:
        with RawPcapReader(str(pcap_path)) as pcap_reader:
            for pkt_data, _ in pcap_reader:
                try:
                    # 提取数据包内容（自动处理异常）
                    pkt_bytes = packet_payload_bytes(pkt_data)
                    if not pkt_bytes:
                        continue

                    # 强制截断超过max_len-2的内容（留CLS/SEP位置）
                    pkt_bytes = pkt_bytes[:max_len-2] if len(pkt_bytes) > max_len-2 else pkt_bytes
                    
                    # 计算需要空间：CLS + 内容 + SEP
                    need_space = 1 + len(pkt_bytes) + 1
                    
                    # 如果当前序列放不下，先保存当前序列
                    if current_len + need_space > max_len:
                        if current_len > 0:  # 有内容才保存
                            # 补PAD并保存
                            seq_arr = np.full(max_len, PAD_ID, dtype=np.uint8)
                            seq_arr[:current_len] = current_seq[:current_len]
                            features.append(seq_arr)

                        # 开始新序列
                        current_seq = [CLS_ID]
                        current_len = 1
                        n_pkts_packed = 0

                    # 添加当前包到序列
                    current_seq.extend(np.frombuffer(pkt_bytes, dtype=np.uint8))
                    current_seq.append(SEP_ID)
                    current_len += len(pkt_bytes) + 1
                    n_pkts_packed += 1

                except Exception as pkt_error:
                    print(f"Skipping corrupt packet in {pcap_path}: {str(pkt_error)}")
                    continue

        # 保存最后未满的序列
        if current_len > 1:
            seq_arr = np.full(max_len, PAD_ID, dtype=np.uint8)
            seq_arr[:min(current_len, max_len)] = current_seq[:max_len]
            features.append(seq_arr)
            
    except Exception as e:
        print(f"Error processing {pcap_path}: {str(e)}")
        
    return np.stack(features) if features else None

def extract_label_from_path(pcap_path):
    path_str = str(pcap_path).lower()
    malicious_keywords = ['malware', 'attack', 'exploit', 'phishing', 'botnet']
    is_malicious = any(kw in path_str for kw in malicious_keywords)
    return 1 if is_malicious else 0

def save_chunks(features, labels, output_dir, chunk_size):
    os.makedirs(os.path.join(output_dir, 'chunks'), exist_ok=True)
    
    num_chunks = int(np.ceil(len(features) / chunk_size))
    metadata = {
        'total_samples': len(features),
        'chunk_size': chunk_size,
        'num_chunks': num_chunks,
        'max_len': MAX_LEN,
        'labels': {
            'malicious': int(np.sum(labels)),
            'normal': len(labels) - int(np.sum(labels))
        }
    }
    
    for i in range(num_chunks):
        start = i * chunk_size
        end = start + chunk_size
        chunk_features = features[start:end]
        chunk_labels = labels[start:end]
        
        np.save(os.path.join(output_dir, 'chunks', f'features_{i:04d}.npy'), chunk_features)
        np.save(os.path.join(output_dir, 'chunks', f'labels_{i:04d}.npy'), chunk_labels)
    
    return metadata

def batch_process_dir(pcap_dir, output_dir, max_len=MAX_LEN, chunk_size=CHUNK_SIZE):
    pcap_files = list(Path(pcap_dir).rglob('*.pcap'))
    print(f"[{pcap_dir}] Found {len(pcap_files)} PCAP files")

    # Process PCAP files in parallel
    with Pool(NUM_WORKERS) as pool:
        results = list(tqdm(
            pool.starmap(process_single_pcap_concat, [(f, max_len) for f in pcap_files]),
            total=len(pcap_files),
            desc="Processing PCAPs"
        ))

    # Aggregate results
    all_features = []
    all_labels = []
    file_metadata = []
    
    for pcap_path, feats in zip(pcap_files, results):
        if feats is None or len(feats) == 0:
            continue
            
        label = extract_label_from_path(pcap_path)
        all_features.append(feats)
        all_labels.extend([label] * len(feats))
        
        file_metadata.append({
            'pcap_path': str(pcap_path),
            'num_packets': len(feats),
            'label': label,
            'features_shape': feats.shape,
            'included_in_chunks': True
        })

    if not all_features:
        print(f'No valid packets in {pcap_dir}')
        return

    # Combine and save chunks
    features = np.concatenate(all_features)
    labels = np.array(all_labels, dtype=np.uint8)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save chunks and get global metadata
    global_metadata = save_chunks(features, labels, output_dir, chunk_size)
    global_metadata['files'] = file_metadata
    
    # Save complete metadata
    with open(f"{output_dir}/metadata.json", "w") as f:
        json.dump(global_metadata, f, indent=2)

    print(f"\nSaved to {output_dir}: Total packets: {len(features)}, "
          f"Malicious: {int(np.sum(labels))}, Normal: {len(labels) - int(np.sum(labels))}")
    print(f"Data split into {global_metadata['num_chunks']} chunks of size {chunk_size}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process PCAP files into chunked numpy arrays for ML training')
    parser.add_argument('--input_root', type=str, default='../../../raw_data', 
                       help='Root directory containing PCAP files')
    parser.add_argument('--output_root', type=str, default='cpt_processed_data', 
                       help='Output directory for processed data')
    parser.add_argument('--max_len', type=int, default=MAX_LEN,
                       help='Maximum sequence length for tokenized packets')
    parser.add_argument('--chunk_size', type=int, default=CHUNK_SIZE,
                       help='Number of samples per chunk file')
    parser.add_argument('--num_workers', type=int, default=NUM_WORKERS,
                       help='Number of parallel workers for processing')
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    
    print(f"Starting PCAP processing with configuration:")
    print(f"  Input directory: {input_root}")
    print(f"  Output directory: {output_root}")
    print(f"  Max sequence length: {args.max_len}")
    print(f"  Chunk size: {args.chunk_size}")
    print(f"  Workers: {args.num_workers}\n")

    for sub_dir in input_root.iterdir():
        if sub_dir.is_dir():
            output_dir = output_root / sub_dir.name
            print(f'\n===== Processing directory: {sub_dir} =====')
            batch_process_dir(
                sub_dir, 
                output_dir, 
                max_len=args.max_len,
                chunk_size=args.chunk_size
            )
    
    print("\nAll processing tasks completed!")