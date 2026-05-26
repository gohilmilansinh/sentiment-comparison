"""
DistilBERT model for sentiment classification.
"""

import torch
import torch.nn as nn
from transformers import DistilBertModel

class DistilBERTClassifier(nn.Module):
    def __init__(self, dropout=0.3):
        super(DistilBERTClassifier, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.distilbert.config.hidden_size, 1)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, hidden_size)
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)  # (batch, 1)
        return logits  # raw logits, no sigmoid