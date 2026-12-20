
import torch
import torch.nn.functional as F

B = 1
T = 5
C = 4

x = torch.randn(B, T, C)

print("Input shape:", x.shape)

wei = torch.zeros(T, T)

tril = torch.tril(torch.ones(T, T))

wei = wei.masked_fill(tril == 0, float("-inf"))

wei = F.softmax(wei, dim=-1)

print("\nAttention weights:")
print(wei)

out = wei @ x

print("\nOutput shape:", out.shape)
print("\nOutput:")
print(out)
