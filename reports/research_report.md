# Comparative Study: LSTM with Attention vs BiLSTM for Sentiment Classification

**Author:** Milansinh Manojkumar Gohil 
**Date:** May 2026  
**Repository:** [https://github.com/gohilmilansinh/sentiment-comparison
](https://github.com/gohilmilansinh/sentiment-comparison)
---

## Abstract

This study benchmarks two recurrent neural network architectures for sentiment analysis on the IMDB movie review dataset (50,000 reviews). The LSTM augmented with additive attention significantly outperforms a standard bidirectional LSTM (BiLSTM), achieving **84.0% accuracy** and **83.6% F1-score**, while the BiLSTM fails to learn due to vanishing gradients (51.8% accuracy, 18.5% F1). The attention mechanism’s ability to provide direct gradient paths is identified as the key factor. These results demonstrate that simple architectural changes can overcome fundamental RNN training challenges.

---

## 1. Introduction

Sentiment classification is a core NLP task with applications in social media monitoring, market analysis, and customer feedback. While transformer-based models (e.g., BERT) achieve state-of-the-art results, recurrent neural networks (RNNs) remain relevant for resource-constrained environments and as pedagogical baselines. This work compares two popular RNN variants:

- **BiLSTM** (bidirectional LSTM) – standard baseline
- **LSTM+Attention** – same backbone with additive attention over time steps

We evaluate on the IMDB dataset, analyze performance metrics (accuracy, F1, precision, recall), and discuss why attention helps where vanilla BiLSTM fails.

---

## 2. Methodology

### 2.1 Dataset

- **IMDB** (Maas et al., 2011): 50,000 movie reviews, balanced 25k positive / 25k negative.
- Split: 25,000 train, 25,000 test (original split).
- Preprocessing:
  - Tokenization with top 20,000 words.
  - Sequence length fixed to 256 (padding/truncation).
  - Labels: positive=1, negative=0.

### 2.2 Model Architectures

Both models share the same embedding size (128) and LSTM parameters to ensure fair comparison.

| Component | BiLSTM | LSTM+Attention |
|-----------|--------|----------------|
| Embedding | 128-dim, vocab=20004 | same |
| LSTM | 2-layer, hidden=128, bidirectional | same |
| Dropout | 0.5 after LSTM | 0.5 after context vector |
| Aggregation | Concatenate last forward/backward states | Attention-weighted sum over all time steps |
| Output | Sigmoid (FC: 256→1) | Sigmoid (FC: 256→1) |
| Parameters | ≈2.3M | ≈2.5M |

**Attention mechanism (Bahdanau style):**  
Given LSTM outputs \( h_1, h_2, ..., h_T \), we compute attention scores \( e_t = v^\top \tanh(W h_t) \), weights \( \alpha_t = \text{softmax}(e_t) \), and context vector \( c = \sum_t \alpha_t h_t \). This context replaces the last hidden state used in BiLSTM.

### 2.3 Training Setup

- Loss: Binary Cross-Entropy
- Optimizer: AdamW (learning rate = 1e-3)
- Batch size: 64
- Epochs: 5 (with early stopping based on validation F1)
- Regularization: dropout, weight decay (1e-5)
- Device: NVIDIA RTX 3050 Laptop GPU (4GB)

---

## 3. Results

### 3.1 Quantitative Comparison

| Model | Accuracy | F1-Score | Precision | Recall | Parameters | Training Time (GPU) |
|-------|----------|----------|-----------|--------|------------|---------------------|
| BiLSTM | 51.8%    | 18.5%    | 50.0%     | 50.0%  | 2.3M       | 300s               |
| **LSTM+Attention** | **84.0%** | **83.6%** | 84.0% | 84.0% | 2.5M | 489s |

**Key finding:** Attention improves F1 by **+65.1 percentage points** over the baseline.

### 3.2 Visualizations

**Performance Comparison:**  
![Comparison Plot](figures/comparison.png)  
*Figure 1: Accuracy, F1, training time, and parameter count for both models.*

**Confusion Matrix – LSTM+Attention:**  
![Confusion Matrix](figures/lstm_attention_cm.png)  
*Figure 2: Confusion matrix of the best model (LSTM+Attention) on test set.*

---

## 4. Discussion

### 4.1 Why BiLSTM Failed

The BiLSTM model exhibits **loss stuck at ~0.693** (chance level) and accuracy ~50% throughout training. This is a classic symptom of vanishing gradients in deep bidirectional LSTMs. Gradients flowing through many time steps become exponentially small, preventing effective weight updates. The concatenation of the last forward/backward hidden states also loses information from earlier time steps.

### 4.2 How Attention Helps

Attention creates **direct gradient paths** from the loss to every time step via the weighted sum operation. The context vector is a linear combination of all hidden states, so gradients can bypass the recurrent connections. This alleviates the vanishing gradient problem and allows the model to learn long-range dependencies. As a result, LSTM+Attention converges quickly (by epoch 3) and achieves high accuracy.

### 4.3 Trade-offs

- **Computational cost:** Attention adds ~8% more parameters and ~63% longer training time (489s vs 300s), but the performance gain is substantial.
- **Inference speed:** Attention requires computing all hidden states before weighting, but modern hardware makes this negligible for sequences of length 256.

---

## 5. Conclusion

This study demonstrates that adding an attention mechanism to a standard LSTM dramatically improves sentiment classification performance compared to a vanilla BiLSTM. The attention module mitigates vanishing gradients, enabling the model to learn relevant patterns across the entire input sequence. LSTM+Attention achieves 84.0% accuracy and 83.6% F1 on IMDB, making it a strong and efficient baseline for resource-constrained NLP tasks.

**Future work** will extend this comparison to transformer-based architectures (DistilBERT) to quantify the performance gap between RNNs and pre-trained transformers on the same dataset.

---

## 6. Reproducibility

All code, experiment logs, and trained models are available at:  
[https://github.com/gohilmilansinh/sentiment-comparison](https://github.com/gohilmilansinh/sentiment-comparison)

To reproduce the results:
```bash
git clone https://github.com/gohilmilansinh/sentiment-comparison.git
cd sentiment-comparison
pip install -r requirements.txt
python run_experiment.py
