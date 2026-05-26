"""
Quick test for BiLSTM forward pass.
"""

import torch
from src.models.bilstm import BiLSTM

# Simulate vocab size
vocab_size = 20000
batch_size = 4
seq_len = 50

model = BiLSTM(vocab_size=vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5)

# Random input (indices)
x = torch.randint(0, vocab_size, (batch_size, seq_len))

# Forward pass
with torch.no_grad():
    output = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Output values (sigmoid): {output[:5]}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print("✅ BiLSTM model works!")