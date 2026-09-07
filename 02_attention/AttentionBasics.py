import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

# 3 tokens
# each token has embedding dimension = 4

x = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],   # token 1
    [0.0, 2.0, 0.0, 2.0],   # token 2
    [1.0, 1.0, 1.0, 1.0]    # token 3
])

d_model = 4  # model dimension

W_q = nn.Linear(d_model, d_model, bias=False)
W_k = nn.Linear(d_model, d_model, bias=False)
W_v = nn.Linear(d_model, d_model, bias=False)

Q = W_q(x)
K = W_k(x)
V = W_v(x)

scores = Q @ K.T
scores = scores / math.sqrt(d_model)

print("\nRaw attention scores:")
print(scores)

print("Shape:", scores.shape)

print("\nScaled scores:")
print(scores)

attention_weights = F.softmax(scores, dim=-1)  # Softmax

attention_output = attention_weights @ V  # Weighted sum of Values

x_after_attention = x + attention_output # attention residual connection

# MLP

mlp = nn.Sequential(
    nn.Linear(d_model, 4 * d_model),
    nn.GELU(),
    nn.Linear(4 * d_model, d_model)
)

mlp_output = mlp(x_after_attention)

# MLP residual connection
output = x_after_attention + mlp_output


print("\nAttention weights:")
print(attention_weights)

print("\nAttention output:")
print(attention_output)

print("\nAfter attention residual:")
print(x_after_attention)

print("\nMLP output:")
print(mlp_output)

print("\nFinal output:")
print(output)