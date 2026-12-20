
import torch
import torch.nn as nn
import torch.nn.functional as F

batch_size = 32
block_size = 64
max_iters = 3000
learning_rate = 3e-4
n_embd = 128
num_heads = 4
n_layer = 4
dropout = 0.2

device = "mps" if torch.backends.mps.is_available() else "cpu"

with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)

split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        wei = q @ k.transpose(-2, -1)
        wei = wei * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // num_heads
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention()
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

model = GPTLanguageModel().to(device)



print("GPT model created successfully!")
print("Device:", device)
print("Parameters:", sum(p.numel() for p in model.parameters()))

@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}

    for split_name in ["train", "val"]:
        losses = torch.zeros(100)

        for k in range(100):
            x, y = get_batch(split_name)
            logits, loss = model(x, y)
            losses[k] = loss.item()

        results[split_name] = losses.mean().item()

    model.train()
    return results

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("\nStarting training...\n")

for step in range(max_iters):
    if step % 500 == 0:
        losses = estimate_loss()
        print(
            "Step:", step,
            "Train loss:", round(losses["train"], 4),
            "Val loss:", round(losses["val"], 4)
        )

    x, y = get_batch("train")

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print("\nTraining completed!")

torch.save(model.state_dict(), "checkpoints/gpt_model.pth")

print("Model saved as gpt_model.pth")

print("\nGenerating text...\n")

model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)

generated = model.generate(context, max_new_tokens=1000)

output = decode(generated[0].tolist())

print("Generated Shakespeare-like text:\n")
print(output)

with open("outputs/generated.txt", "w", encoding="utf-8") as f:
    f.write(output)

print("\nGenerated text saved to outputs/generated.txt")

@torch.no_grad()
def evaluate_model():
    model.eval()

    results = {}

    for split_name in ["train", "val"]:
        losses = []

        for _ in range(100):
            x, y = get_batch(split_name)
            logits, loss = model(x, y)
            losses.append(loss.item())

        avg_loss = sum(losses) / len(losses)
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        results[split_name] = (avg_loss, perplexity)

    model.train()

    return results

results = evaluate_model()

print("\nFINAL MODEL EVALUATION")

for split_name, values in results.items():
    print(split_name.upper())
    print("Loss:", round(values[0], 4))
    print("Perplexity:", round(values[1], 4))
