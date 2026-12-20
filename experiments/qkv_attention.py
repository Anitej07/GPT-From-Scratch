
import torch
import torch.nn as nn
import torch.nn.functional as F

B = 1
T = 5
C = 16
head_size = 8

x = torch.randn(B, T, C)

key = nn.Linear(C, head_size)
query = nn.Linear(C, head_size)
value = nn.Linear(C, head_size)

k = key(x)
q = query(x)
v = value(x)

print("Input shape:", x.shape)
print("Query shape:", q.shape)
print("Key shape:", k.shape)
print("Value shape:", v.shape)

wei = q @ k.transpose(-2, -1)
wei = wei * (head_size ** -0.5)

tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float("-inf"))

wei = F.softmax(wei, dim=-1)

out = wei @ v

print("\nAttention weights:")
print(wei)

print("\nFinal output shape:", out.shape)
print("\nFinal output:")
print(out)
