import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        d_k = Q.size(-1)
        scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)
        weights = F.softmax(scores, dim=-1)
        out = weights @ V

        return out
    

att = SimpleAttention(d_model=4)
x = torch.randn(1, 3, 4)   # [batch=1, tokens=3, dim=4]
out = att(x)
print(out)
print(out.shape)