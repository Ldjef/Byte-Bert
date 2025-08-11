import torch.nn as nn
import torch
from torch.utils.checkpoint import checkpoint

# forward激活值不采用全部保存到显存的方案，而是用checkpoint部分保存，采用这样的方法使得显存占用回到一个合理的区间
class ByteBertEncoder(nn.Module):
    def __init__(self,
                 vocab_size=260,         # 字节数+特殊符号
                 embed_dim=768,
                 num_layers=12,
                 num_heads=12,
                 hidden_dim=3072,
                 max_len=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(embed_dim, num_heads, hidden_dim)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        # x: [batch, seq]
        batch_size, seq_len = x.size()
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.embedding(x) + self.pos_embedding(pos)         # [batch, seq, embed_dim]
        x = x.permute(1, 0, 2)                                 # [seq, batch, embed_dim]

        # 使用gradient checkpointing节省显存
        for layer in self.transformer.layers:
            x = checkpoint(layer, x)
        # 若你有mask/更多输入，需要传mask

        x = self.transformer.norm(x) if self.transformer.norm is not None else x
        x = x.permute(1, 0, 2)                                 # [batch, seq, embed_dim]
        logits = self.fc(x)                                    # [batch, seq, vocab_size]
        return logits