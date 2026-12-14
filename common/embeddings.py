# Pre-trained GloVe Twitter embeddings shared between all the models of the repo:
# mapping of tweet tokens to GloVe tokens, centroids (MLP) and the embedding matrix (RNN, CNN)
import re
import numpy as np
import gensim.downloader as api

SEED = 2026
GLOVE_NAME = 'glove-twitter-200'

def load_glove(name=GLOVE_NAME):
    return api.load(name)

# Mapping to address the special tokens (e.g. '<user>', '<smile>', '<number>')
# introduced by the embeddings (instead of '@user', ':)', '5' )
EMOTICONS = {
    ':)': '<smile>', ':-)': '<smile>', ';)': '<smile>', ';-)': '<smile>',
    '(:': '<smile>', '(;': '<smile>', '=)': '<smile>', ":')": '<smile>',
    ':d': '<lolface>', ':-d': '<lolface>', ';d': '<lolface>', ':p': '<lolface>',
    ':(': '<sadface>', ':-(': '<sadface>', '):': '<sadface>', ":'(": '<sadface>',
    ':/': '<neutralface>', ':-/': '<neutralface>', '/:': '<neutralface>',
    '<3': '<heart>',
}

def to_glove(tok, kv):
    if tok in kv.key_to_index:  # known as is ('#happy', 'not', 'lol')
        return tok
    if tok == '@user':  # @user -> <user>
        return '<user>'
    if tok.lower() in EMOTICONS: # emoticons mapping (all are lowercase)
        return EMOTICONS[tok.lower()]
    if tok.startswith('#') and len(tok) > 1:         # unknown hashtag -> keep the word after the #
        return tok[1:]
    if re.fullmatch(r'\d+([.,]\d+)?|\d+(st|nd|rd|th)', tok):   # '5', '3.14', '1st', '23rd' -> <number>
        return '<number>'
    if "'" in tok:                                   # "i'm" -> 'i', "tomorrow's" -> 'tomorrow'
        return tok.split("'")[0]
    return tok                                       # if it stays unknown -> ignored

def text_centroid(tokens, kv):
    glove_toks = [to_glove(t, kv) for t in tokens]
    vectors = [kv[w] for w in glove_toks if w in kv.key_to_index]
    if not vectors:                              # tweets with only unknown words become zero vectors
        return np.zeros(kv.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)

# Embedding matrix of the vocabulary where row i is the vector of the token with id i
# token with a GloVe vector keeps its pre-trained vector, <pad> has a zeros vector
# and all the others (<unk> and frequent tokens without a GloVe vector) have a random vector,
# with the same std as the GloVe vectors, so that it has the same scale as the pre-trained ones
def embedding_matrix(vocab, kv):
    rng = np.random.default_rng(SEED)
    embeddings = rng.normal(0, np.std(kv.vectors), (len(vocab), kv.vector_size)).astype(np.float32)
    embeddings[vocab['<pad>']] = 0
    found = 0 # tokens of the vocabulary with a pre-trained vector
    for token, index in vocab.items():
        if token not in ('<pad>', '<unk>') and token in kv.key_to_index:
            embeddings[index] = kv[token] # row of the token = its GloVe vector
            found += 1
    print(f'GloVe coverage: {found / max(1, len(vocab)-2):.1%} | shape: {embeddings.shape}')
    return embeddings