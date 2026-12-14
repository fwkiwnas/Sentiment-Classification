# MLP classifier and its tuned hyperparameters (used by later notebooks as a baseline)
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_hidden, output_dim, dropout):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))  # Dense Layer
            layers.append(nn.ReLU()) # ReLU activation
            layers.append(nn.Dropout(dropout)) # Dropout (in training zeros each activation w.p dropout)
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))   # output layer gives raw logits (before softmax)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# Best configurations (validation macro-F1) of the grid search in mlp_sentiment.ipynb
BEST_MLP_SVD   = dict(hidden_dim=256, n_hidden=2, dropout=0.5, lr=3e-4)
BEST_MLP_GLOVE = dict(hidden_dim=256, n_hidden=1, dropout=0.7, lr=1e-3)