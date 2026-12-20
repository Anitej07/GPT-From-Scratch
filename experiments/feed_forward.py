
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(0.2)
        )

    def forward(self, x):
        return self.network(x)

B = 1
T = 8
C = 32

x = torch.randn(B, T, C)

model = FeedForward(C)

out = model(x)

print("Input shape:", x.shape)
print("Output shape:", out.shape)
print("Feed Forward output:")
print(out)
