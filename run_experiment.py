"""
Main script to train and compare all three models.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
import time
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Import models and data loaders
from src.models.bilstm import BiLSTM
from src.models.lstm_attention import LSTMWithAttention
from src.models.distilbert_model import DistilBERTClassifier
from src.data.dataset import prepare_token_dataloaders
from src.training.trainer import train_epoch, evaluate
from src.training.metrics import calculate_metrics

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def plot_confusion_matrix(cm, model_name, save_path='reports/figures/'):
    os.makedirs(save_path, exist_ok=True)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{save_path}/{model_name.lower()}_cm.png')
    plt.close()

def train_model(model, train_loader, val_loader, model_name, device, epochs=5, lr=1e-3):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=lr)
    
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")
    
    start_time = time.time()
    best_val_f1 = 0
    
    for epoch in range(epochs):
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), f'experiments/best_{model_name.lower()}.pt')
    
    train_time = time.time() - start_time
    
    # Final evaluation
    model.load_state_dict(torch.load(f'experiments/best_{model_name.lower()}.pt'))
    _, final_acc, final_f1, preds, labels = evaluate(model, val_loader, criterion, device)
    metrics = calculate_metrics(labels, preds)
    params = count_parameters(model)
    
    plot_confusion_matrix(metrics['confusion_matrix'], model_name)
    
    result = {
        'model': model_name,
        'accuracy': final_acc,
        'f1_score': final_f1,
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'training_time_sec': train_time,
        'parameters': params
    }
    return result

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Prepare data
    print("\nLoading token-based data (for BiLSTM and LSTM+Attention)...")
    token_train_loader, token_val_loader, vocab_size = prepare_token_dataloaders(batch_size=64, max_len=256)
    
    # print("\nLoading transformer data (for DistilBERT)...")
    # transformer_train_loader, transformer_val_loader, tokenizer = prepare_transformer_dataloaders(batch_size=16, max_len=256, max_samples=5000)
    
    results = []
    
    # Model 1: BiLSTM
    model_bilstm = BiLSTM(vocab_size=vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5).to(device)
    res = train_model(model_bilstm, token_train_loader, token_val_loader, "BiLSTM", device, epochs=5, lr=1e-3)
    results.append(res)
    
    # Model 2: LSTM+Attention
    model_lstm_attn = LSTMWithAttention(vocab_size=vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5).to(device)
    res = train_model(model_lstm_attn, token_train_loader, token_val_loader, "LSTM_Attention", device, epochs=5, lr=1e-3)
    results.append(res)
    
    # # Model 3: DistilBERT
    # model_distilbert = DistilBERTClassifier().to(device)
    # res = train_model(model_distilbert, transformer_train_loader, transformer_val_loader, "DistilBERT", device, epochs=3, lr=2e-5)
    # results.append(res)
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('results/comparison_results.csv', index=False)
    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60)
    print(df.to_string(index=False))
    
    # Plot comparison
    plt.figure(figsize=(10,5))
    x = np.arange(len(df))
    width = 0.35
    
    plt.subplot(1,2,1)
    plt.bar(x - width/2, df['accuracy'], width, label='Accuracy')
    plt.bar(x + width/2, df['f1_score'], width, label='F1-Score')
    plt.xticks(x, df['model'])
    plt.ylabel('Score')
    plt.title('Performance Comparison')
    plt.legend()
    
    plt.subplot(1,2,2)
    plt.bar(x, df['training_time_sec'], color='orange')
    plt.xticks(x, df['model'])
    plt.ylabel('Time (seconds)')
    plt.title('Training Time Comparison')
    plt.tight_layout()
    plt.savefig('reports/figures/comparison.png')
    plt.show()
    
    print("\n✅ Experiment complete! Results saved to results/comparison_results.csv")

if __name__ == "__main__":
    main()