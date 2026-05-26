import torch
import torch.nn as nn

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5):
        super(BiLSTM, self).__init__()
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
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
    def forward(self, x):
        embedded = self.embedding(x)  # (batch, seq, embed)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # hidden shape: (num_layers*2, batch, hidden_dim)
        # For bidirectional, the last hidden states for forward and backward are at indices:
        # forward: hidden[-2, :, :], backward: hidden[-1, :, :]
        hidden_forward = hidden[-2, :, :]   # (batch, hidden_dim)
        hidden_backward = hidden[-1, :, :]  # (batch, hidden_dim)
        hidden_cat = torch.cat((hidden_forward, hidden_backward), dim=1)  # (batch, hidden_dim*2)
        hidden_cat = self.dropout(hidden_cat)
        output = self.fc(hidden_cat).squeeze(1)  # (batch)
        return torch.sigmoid(output)