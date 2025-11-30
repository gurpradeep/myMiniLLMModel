import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        
        # Big linear layers that produce all heads at once
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        
        # Final projection
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.size()   # batch, tokens, channels

        # 1) Compute raw Q,K,V 
        Q = self.Wq(x)   # [B,T,C]
        K = self.Wk(x)
        V = self.Wv(x)

        # 2) Split into heads
        # [B,T,C] -> [B,heads,T,d_head]
        Q = Q.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.d_head).transpose(1, 2)

        # 3) Scaled dot-product attention per head
        scores = Q @ K.transpose(-2, -1) / (self.d_head ** 0.5)
        weights = F.softmax(scores, dim=-1)
        out = weights @ V   # [B,heads,T,d_head]

        # 4) Put heads back together
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 5) Final projection
        return self.Wo(out)

mha = MultiHeadAttention(d_model=8, num_heads=2)
x = torch.randn(1, 3, 8)  # [batch, tokens, channels]
out = mha(x)

print(out)
print(out.shape)