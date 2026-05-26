"""
LSTM with Attention mechanism for sentiment classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    """Additive attention (Bahdanau style)."""
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_dim*2) for bidirectional
        # Compute attention scores
        attention_scores = self.attention(lstm_output)  # (batch, seq_len, 1)
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch, seq_len, 1)
        # Weighted sum
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)  # (batch, hidden_dim*2)
        return context_vector, attention_weights

class LSTMWithAttention(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5):
        super(LSTMWithAttention, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        # Attention mechanism over hidden states (bidirectional -> hidden_dim*2)
        self.attention = Attention(hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embedding_dim)
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden_dim*2)
        # Apply attention
        context_vector, attention_weights = self.attention(lstm_out)  # (batch, hidden_dim*2)
        context_vector = self.dropout(context_vector)
        out = self.fc(context_vector)  # (batch, 1)
        out = torch.sigmoid(out)
        return out.squeeze(), attention_weights  # return weights for visualization