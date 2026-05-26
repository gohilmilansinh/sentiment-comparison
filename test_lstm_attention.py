"""
Test LSTM+Attention model forward pass.
"""

import torch
from src.models.lstm_attention import LSTMWithAttention

vocab_size = 20000
batch_size = 4
seq_len = 50

model = LSTMWithAttention(vocab_size=vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5)

x = torch.randint(0, vocab_size, (batch_size, seq_len))

with torch.no_grad():
    output, attention_weights = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Attention weights shape: {attention_weights.shape}")
print(f"Output values: {output[:5]}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print("✅ LSTM+Attention model works!")