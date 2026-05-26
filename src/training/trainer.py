"""
Unified trainer for all models.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in dataloader:
        # Handle tuple or list (token-based models)
        if isinstance(batch, (tuple, list)):
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            loss = criterion(outputs, labels)
        elif isinstance(batch, dict):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits.squeeze()
            else:
                outputs = outputs.squeeze()
            outputs = torch.sigmoid(outputs)
            loss = criterion(outputs, labels)
        else:
            raise TypeError(f"Unknown batch type: {type(batch)}")
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = (outputs > 0.5).int().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    return avg_loss, acc, f1

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (tuple, list)):
                inputs, labels = batch
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                loss = criterion(outputs, labels)
            elif isinstance(batch, dict):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                outputs = model(input_ids, attention_mask=attention_mask)
                if hasattr(outputs, 'logits'):
                    outputs = outputs.logits.squeeze()
                else:
                    outputs = outputs.squeeze()
                outputs = torch.sigmoid(outputs)
                loss = criterion(outputs, labels)
            else:
                raise TypeError(f"Unknown batch type: {type(batch)}")
            
            total_loss += loss.item()
            preds = (outputs > 0.5).int().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    return avg_loss, acc, f1, all_preds, all_labels