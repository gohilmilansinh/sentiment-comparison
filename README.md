# Sentiment Classification: LSTM with Attention vs BiLSTM

## Results
| Model | Accuracy | F1-Score | Params | Training Time |
|-------|----------|----------|--------|----------------|
| BiLSTM | 51.8% | 18.5% | 2.3M | 300s |
| **LSTM+Attention** | **84.0%** | **83.6%** | 2.5M | 489s |

## Quick Start
```bash
pip install -r requirements.txt
python run_experiment.py
