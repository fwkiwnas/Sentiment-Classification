# Stacked CNN with n-gram filters, residual connections
# and global max-pooling for tweet classification
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset.tweeteval import N_CLASSES
from common.sequences import PAD

class ResidualCNN(nn.Module):
    def __init__(self, emb_matrix, ngrams, n_layers, dropout, freeze=True, char_encoder=None):
        super().__init__()

        # Character-based word embeddings which areconcatenated to the GloVe ones
        self.char_encoder = char_encoder
        char_dim = char_encoder.output_dim if char_encoder is not None else 0

        # number of filters per conv is the dimension of the GloVe and char embedings
        # so that the first residual (embeddings + conv output) has matching dimensions.
        filters = emb_matrix.shape[1] + char_dim

        # Pre-trained GloVe embeddings (torch.tensor copies the matrix, so models never share it)
        # when freeze=True the embeddings are not updated in training, <pad> row stays zero
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=freeze, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)

        # One branch per n-gram size, each a stack of n_layers convolutions
        # every conv looks at windows of n consecutive tokens, padding='same' keeps the length T,
        # and in/out channels are equal (= filters), so that the residual connections can be added
        self.branches = nn.ModuleList([
            nn.ModuleList([nn.Conv1d(filters, filters, kernel_size=n, padding='same') for _ in range(n_layers)])
            for n in ngrams
        ])

        # Output layer: concatenation of the max-pooled vectors
        # of all branches, one logit per class
        self.output = nn.Linear(len(ngrams) * filters, N_CLASSES)


    def forward(self, x):
        # x is either word ids (B, T), or word and character ids (B, T, 1+W) when there is a char encoder
        if self.char_encoder is not None:
            ids, chars = x[..., 0].long(), x[..., 1:]
        else:
            ids = x
        mask = (ids != PAD).unsqueeze(1)        # (B, 1, T)

        x = self.embedding(ids)                 # (B, T, E)
        if self.char_encoder is not None:
            x = torch.cat([x, self.char_encoder(chars)], dim=-1)   # (B, T, E + c)
        x = self.dropout(x).transpose(1, 2)     # (B, E + c, T)

        pooled = []                             # one max-pooled vector per branch
        for branch in self.branches:            # one branch per n-gram size
            h = x                               # every branch starts from the embeddings
            for conv in branch:                 # stack of n_layers convolutions
                h = F.relu(conv(h)) + h         # residual: input of the layer added to its output, (B, E, T)
                h = h * mask                    # pads back to zero, so they never leak into the real tokens
            # Global max-pooling over the real tokens only: pads get -inf, so they never win the max
            h = h.masked_fill(~mask, float('-inf')).max(dim=2).values   # (B, E)
            pooled.append(h)

        x = torch.cat(pooled, dim=1)            # (B, len(ngrams) * E)
        logits = self.output(self.dropout(x))   # (B, N_CLASSES), raw logits (softmax in the loss)
        return logits

# Character-based word embeddings is a convolution over the characters of every word,
# and the word vector is the max-pooling of its outputs over the characters
class CharCNN(nn.Module):
    def __init__(self, n_chars, char_emb_dim=32, char_filters=64, kernel_size=3):
        super().__init__()
        # The initial matrix is random (which means is trainable), there are no pre-trained 
        # character embeddings and we need the network to learn them by itsself
        self.embedding = nn.Embedding(n_chars, char_emb_dim, padding_idx=PAD) 
        self.conv = nn.Conv1d(char_emb_dim, char_filters, kernel_size=kernel_size, padding='same')
        self.output_dim = char_filters

    def forward(self, chars):
        # chars (B, T, W): character ids of every word of every tweet
        B, T, W = chars.shape
        flat = chars.reshape(B * T, W)              # every word becomes a sequence of characters
        real = (flat != PAD).any(dim=1)             # padding words have no characters
        words = flat[real]                          # (n_real, W)

        h = self.embedding(words).transpose(1, 2)   # (n_real, char_emb_dim, W)
        h = F.relu(self.conv(h))                    # (n_real, char_filters, W): character n-gram features
        char_mask = (words != PAD).unsqueeze(1)     # (n_real, 1, W)
        h = h.masked_fill(~char_mask, float('-inf')).max(dim=2).values   # max over the real characters

        # Padding words keep a zero vector (needed by the residuals of the word-level CNN)
        word_vecs = h.new_zeros(B * T, self.output_dim)
        word_vecs[real] = h
        return word_vecs.reshape(B, T, -1)          # (B, T, char_filters)

BEST_CNN = None