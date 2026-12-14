# From tokenized tweets to padded sequences of token ids
# Shared by all the models of the repo that use word embeddings 
from collections import Counter

import torch

from common.embeddings import to_glove

PAD, UNK = 0, 1 # special ids (padding and unknown words)
MAX_LEN = 64    # longest tweet (over all tweets) is 53 tokens, so there is no truncation
MAX_WORD_LEN = 16   # most of the tokens have at most 15 characters, longer ones are truncated

# Vocabulary {token: id} built from the training tweets only
# A token is kept if it has a pre-trained GloVe vector (of any frequency)
# or if it appears at least min_freq times (it gets a random vector, learned in training)
# All other tokens become <unk>, ids are given by frequency (most frequent first)
def build_vocab(tokenized_tweets, kv, min_freq=2):
    # Use the custom to_glove function to address the special tokens introduced by the embeddings
    # if we counted raw tokens many of them would not correspond to the GloVe embeddings
    counts = Counter(to_glove(token, kv) for tweet in tokenized_tweets for token in tweet)
    vocab = {'<pad>': PAD, '<unk>': UNK} 
    for token, count in counts.most_common():
        if token not in vocab and (token in kv.key_to_index or count >= min_freq):
            vocab[token] = len(vocab)
    return vocab


# Encode and pad each tweet
def encode_tweet(tweet_tokens, vocab, kv,  max_len=MAX_LEN):
    # Map each token (in its GloVe form) to its vocabulary ID or <unk> if not in vocab
    encoded = [vocab.get(to_glove(token, kv), UNK) for token in tweet_tokens]
    # if the initial tweet was empty map it to an unknown id
    # because the RNN needs at least one real token (packing fails with length 0)
    if len(encoded) == 0:
        encoded = [UNK]
    # Pad or truncate to max_len
    return encoded[:max_len] + [PAD] * max(0, max_len - len(encoded))


# Encode every tweet of a split to a tensor of size: (n_tweets, max_len)
# of dtype long as ids are indices of the embedding matrix (and to_input keeps them as they are)
def encode(tokenized_tweets, vocab, kv, max_len=MAX_LEN):
    encoded = [encode_tweet(tweet, vocab, kv, max_len) for tweet in tokenized_tweets]
    return torch.tensor(encoded, dtype=torch.long)
