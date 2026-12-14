# BiGRU with deep self-attention for tweet classification
# Stacked bidirectional GRU over the GloVe embeddings of the tweet, attention MLP over its states,
# and a dense layer (softmax in the loss) over their weighted sum
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from dataset.tweeteval import N_CLASSES
from common.sequences import PAD


# Attention MLP: one score per position then softmax over 
# the real tokens and weighted sum of the states of the RNN
class DeepAttention(nn.Module):
    def __init__(self, input_dim, attn_dim, attn_layers):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(attn_layers):
            layers.append(nn.Linear(in_dim, attn_dim))  # hidden layer of the attention MLP
            layers.append(nn.ReLU()) # ReLU activation
            in_dim = attn_dim
        layers.append(nn.Linear(in_dim, 1)) # output layer gives raw attention score (before softmax)
        self.score = nn.Sequential(*layers)

    def forward(self, outputs, mask):
        # outputs (B, T, 2H): states of the RNN, mask (B, T) True for real tokens
        scores = self.score(outputs).squeeze(-1)  # (B,T): one score per position
        scores = scores.masked_fill(~mask, float('-inf')) # pads get -inf (exp(-inf) = 0 in the softmax)
        weights = torch.softmax(scores, dim=1) # (B, T): sum to 1 over the real tokens of each tweet
        pooled = (weights.unsqueeze(-1) * outputs).sum(dim=1)  # (B, 2H): weighted sum of the states
        return pooled, weights


class BiGRUAttention(nn.Module):
    def __init__(self, emb_matrix, hidden_dim, rnn_layers, attn_layers, attn_dim, dropout, freeze=True):
        super().__init__()
        # Pre-trained GloVe embeddings (torch.tensor copies the matrix, so models never share it)
        # when freeze=True the embeddings are not updated in training, <pad> row stays zero
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=freeze, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        # Stacked bidirectional GRU: each layer reads the tweet left-to-right and right-to-left,
        # the next layer reads the concatenated states of the previous one
        self.rnn = nn.GRU(input_size=emb_matrix.shape[1], hidden_size=hidden_dim,  
                                     num_layers=rnn_layers, bidirectional=True,
                                     batch_first=True, dropout=dropout if rnn_layers > 1 else 0.0)
        # Attention over the 2H-dimensional states (forward ; backward)
        self.attention = DeepAttention(input_dim=2 * hidden_dim, attn_dim=attn_dim, attn_layers=attn_layers)
        # Output layer: from the weighted sum of the states to one logit per class
        self.out = nn.Linear(2 * hidden_dim, N_CLASSES)

    def forward(self, ids, return_attention=False):
        # ids (B, T): padded token ids
        mask = ids != PAD   # (B, T): True for real tokens
        lengths = mask.sum(dim=1).cpu() # (B,): real length of every tweet

        embedded = self.dropout(self.embedding(ids)) # (B, T, E)

        # Packing: the GRU runs only over the real tokens of each tweet
        # (otherwise the backward GRU would read the pads before the real tokens)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        # Back to a padded tensor of the original length T (zeros at the pad positions)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=ids.size(1))

        pooled, weights = self.attention(outputs, mask)  # (B, 2H), (B, T)
        logits = self.out(self.dropout(pooled))          # (B, N_CLASSES), raw logits (softmax in the loss)

        # train and predict_proba need only the logits, the heat-maps need the attention weights too
        return (logits, weights) if return_attention else logits
        
    
# Best configurations (validation macro-F1) of the grid search in rnn_sentiment.ipynb
BEST_RNN = {'hidden_dim': 128, 'attn_dim': 64, 'rnn_layers': 1, 'attn_layers': 1, 'dropout': 0.3, 'lr': 0.001}