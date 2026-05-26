"""
Test DistilBERT model forward pass (just load and run a sample).
"""

import torch
from src.models.distilbert_model import DistilBERTClassifier
from transformers import DistilBertTokenizerFast

# Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

# Sample texts
texts = ["This movie was great!", "Terrible film, wasted time."]
encodings = tokenizer(texts, truncation=True, padding='max_length', max_length=256, return_tensors='pt')

model = DistilBERTClassifier(num_classes=1)

with torch.no_grad():
    outputs = model(encodings['input_ids'], encodings['attention_mask'])

print(f"Input texts: {texts}")
print(f"Output shape: {outputs.shape}")
print(f"Predictions (probabilities): {outputs}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print("✅ DistilBERT model works!")