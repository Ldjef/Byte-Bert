import numpy as np
import torch
from torch.utils.data import Dataset

class PcapByteDataset(Dataset):
    """
    支持恶意流量识别的Dataset：
    1. 可用于自监督MLM/CPT（无需标签，自动mask）
    2. 可用于SFT监督训练（带标签）
    """
    def __init__(
        self, x_path,
        y_label_path=None,       # 下游任务恶意/正常（单标签）
        mlm_mode=False,          # True为CPT/MLM（自监督模式）
        vocab_size=260,          # 字节0~255+特殊符号
        mask_token_id=259,       # [MASK]默认259
        pad_token_id=256,
        cls_token_id=257,
        sep_token_id=258,
        mask_prob=0.15
    ):
        self.features = np.load(x_path, mmap_mode='r')
        self.has_label = (y_label_path is not None)
        if self.has_label:
            self.labels = np.load(y_label_path, mmap_mode='r') # 注意shape应为[样本数,]
            assert len(self.features) == len(self.labels)
        else:
            self.labels = None

        self.mlm_mode = mlm_mode
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.mask_prob = mask_prob

    def __len__(self):
        return len(self.features)

    def random_mask(self, input_ids):
        """
        对输入字节序列做MLM/CPT随机mask，返回(masked_input, label)
        仅mask非特殊符号和非pad位
        """
        input_ids = input_ids.clone()
        labels = torch.full_like(input_ids, -100) # -100用于交叉熵忽略
        rand = torch.rand(input_ids.shape)
        # Mask条件: 不为特殊符号/不为pad，且满足mask比例
        mask_arr = (
            (rand < self.mask_prob) &
            (input_ids != self.pad_token_id) &
            (input_ids != self.cls_token_id) &
            (input_ids != self.sep_token_id)
        )
        labels[mask_arr] = input_ids[mask_arr]

        # 替换策略: 80% MASK, 10%随机, 10%原样
        mask_choice = torch.rand(input_ids.shape)
        # 80%用[MASK]
        input_ids[mask_arr & (mask_choice < 0.8)] = self.mask_token_id
        # 10%用随机字节
        rand_tokens = torch.randint(0, self.vocab_size - 4, input_ids.shape, device=input_ids.device)
        input_ids[mask_arr & (mask_choice >= 0.8) & (mask_choice < 0.9)] = rand_tokens[mask_arr & (mask_choice >= 0.8) & (mask_choice < 0.9)]

        # 10%保持原样
        return input_ids, labels

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx].astype(np.int64), dtype=torch.long)

        if self.mlm_mode:
            input_ids, labels = self.random_mask(x)
            return input_ids, labels
        elif self.has_label:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return x, label
        else:
            return x

# === 用法举例 ===

# 1. CPT/MLM 预训练（自监督）
# features.npy应为shape[num_samples, max_len], 填充了pad, CLS, SEP等特殊符号
# ds_mlm = PcapByteDataset('features.npy', mlm_mode=True)
# for input_ids, labels in DataLoader(ds_mlm, batch_size=32):
#     ...

# 2. 下游恶意流量监督任务
# features.npy, labels.npy (恶意流量标签)
# ds_cls = PcapByteDataset('features.npy', y_label_path='labels.npy', mlm_mode=False)
# for x, label in DataLoader(ds_cls, batch_size=32):
#     ...