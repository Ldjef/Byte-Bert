import torch.nn as nn
import torch

class ByteBertEncoder(nn.Module):
    def __init__(self,
                 vocab_size=260,         # 字节数+特殊符号
                 embed_dim=768,
                 num_layers=12,
                 num_heads=12,
                 hidden_dim=3072,
                 max_len=512,
                 output_dim=None):       # 新增
        super().__init__()
        self.vocab_size = vocab_size
        self.output_dim = output_dim or vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(embed_dim, num_heads, hidden_dim)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(embed_dim, self.output_dim)

    def forward(self, x):
        # x: [batch, seq]
        batch_size, seq_len = x.size()
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.embedding(x) + self.pos_embedding(pos)         # [batch, seq, embed_dim]
        x = x.permute(1, 0, 2)                                 # [seq, batch, embed_dim]
        x = self.transformer(x)                                # [seq, batch, embed_dim]
        x = x.permute(1, 0, 2)                                 # [batch, seq, embed_dim]
        logits = self.fc(x)                                    # [batch, seq, output_dim]
        return logits