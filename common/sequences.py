# From tokenized tweets to padded sequences of token ids
# Shared by all the models of the repo that use word embeddings 
from collections import Counter

import torch

from common.embeddings import to_glove

PAD, UNK = 0, 1 # special ids (padding and unknown words)
MAX_LEN = 64  # longest tweet (over all tweets) is 53 tokens, so there is no truncation
MAX_WORD_LEN = 16  # most of the tokens have at most 15 characters, longer ones are truncated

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


# Character vocabulary (an id for every char) is built only from raw form the training tweets,
# (the same approach for '<pad>': 0, '<unk>': 1). These embeddings are meant to help when there are
# no matching GloVe tokens and a <unk> was produced. When a character is seen only min_freq times its
# embedding becomes <unk> (i.e rare emojis or symbols - no need to take care for everything).
def build_char_vocab(tokenized_tweets, min_freq=5):
    counts = Counter(ch for tweet in tokenized_tweets for token in tweet for ch in token)
    char_vocab = {'<pad>': PAD, '<unk>': UNK}
    for ch, count in counts.most_common():
        if count >= min_freq:
            char_vocab[ch] = len(char_vocab)
    return char_vocab


# One token becomes a list of size max_word_len with character ids (truncated and padded)
def encode_word_chars(token, char_vocab, max_word_len=MAX_WORD_LEN):
    encoded = [char_vocab.get(ch, UNK) for ch in token]
    return encoded[:max_word_len] + [PAD] * max(0, max_word_len - len(encoded))


# Every tweet of a split becomes a tensor (n_tweets, max_len, max_word_len) of character ids
# The row t of a tweet is the characters of its t-th token, aligned with the word ids of encode
def encode_chars(tokenized_tweets, char_vocab, max_len=MAX_LEN, max_word_len=MAX_WORD_LEN):
    encoded = []
    for tweet_tokens in tokenized_tweets:
        rows = [encode_word_chars(token, char_vocab, max_word_len) for token in tweet_tokens[:max_len]]
        rows += [[PAD] * max_word_len] * (max_len - len(rows))      # padding positions of the tweet
        encoded.append(rows)
    return torch.tensor(encoded, dtype=torch.int32)


# Word ids (n, T) and character ids (n, T, W) become a single tensor (n, T, 1 + W) where, 
# column 0 is the word id and all the rest columns are the character ids of the word
def with_chars(ids, chars):
    return torch.cat([ids.to(torch.int32).unsqueeze(-1), chars], dim=-1)