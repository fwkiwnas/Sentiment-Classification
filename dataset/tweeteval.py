# TweetEval sentiment dataset: download, loading, cleaning and preprocessing
# Shared by all the models of the repo 
import re
import html
import urllib.request
from pathlib import Path

import pandas as pd
from nltk.tokenize import TweetTokenizer

DATA_DIR = Path(__file__).resolve().parent / 'raw' 
URL = 'https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/'
SPLITS = ['train', 'val', 'test']
CLASS_NAMES = ['Negative', 'Neutral', 'Positive']
N_CLASSES = len(CLASS_NAMES)


def download():
    DATA_DIR.mkdir(exist_ok=True)
    for split in SPLITS:
        for kind in ['text', 'labels']:
            path = DATA_DIR / f'{split}_{kind}.txt'
            if not path.exists():
                urllib.request.urlretrieve(URL + path.name, path)


def read_lines(path):
    with open(path, encoding='utf-8') as f:
        return [line.rstrip('\n') for line in f]


def load_split(split):
    texts = read_lines(DATA_DIR / f'{split}_text.txt')
    labels = read_lines(DATA_DIR / f'{split}_labels.txt')
    assert len(texts) == len(labels), f'{split}: texts and labels differ in length'
    return pd.DataFrame({'text': [t.strip() for t in texts],
                         'label': [int(l) for l in labels]})


def clean_train(train_df):
    labels_per_text = train_df.groupby('text')['label'].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index        # same text with different label
    return (train_df[~train_df['text'].isin(conflicting)]           # remove conflicting tweets
            .drop_duplicates(subset='text')                         # remove exact duplicates
            .reset_index(drop=True))


def load_data():
    """Returns {split: (texts, labels)} as numpy arrays, with the clean train set."""
    download()
    data = {split: load_split(split) for split in SPLITS}
    data['train'] = clean_train(data['train'])

    # Each tweet must be only in a single data split
    train_texts, val_texts, test_texts = (set(data[s].text) for s in SPLITS)
    assert not (train_texts & val_texts) and not (train_texts & test_texts) and not (val_texts & test_texts)
    return {s: (data[s].text.to_numpy(), data[s].label.to_numpy()) for s in SPLITS}


# Tweet preprocessing: minor fixes and text normalization
# There is no need to remove very frequent redundant tokens
# (eg: punctuation or stopwords that do not imply sentiment (,.: and or))
# or very rare tokens (numbers, names, spelling mistakes), all of these will be
# removed by TF-IDF, either will be assigned a very small weight (for being too regular)
# or will be cut off by minimum document frequency 
def normalize_tweet(text):
    text = re.sub(r'@\w+', '@user', text)                          # hide unhidden usernames
    # escape sequences written as text
    text = text.replace('\\u2019', "'").replace('\u2019', "'").replace('\\u002c', ',')
    text = html.unescape(text)                                     # &amp; -> &,  &lt;3 -> <3
    text = text.replace('\\"', ' ').replace('"', ' ')              # double quotes removal
    text = re.sub(r"\b(ca|wo)n't\b",                               # can't -> can not, won't -> will not
                  lambda m: {'ca': 'can', 'wo': 'will'}[m.group(1).lower()] + ' not', text, flags=re.I)
    text = re.sub(r"n't\b", ' not', text, flags=re.I)              # don't -> do not, isn't -> is not
    return re.sub(r'\s+', ' ', text).strip()                       # from multiple spaces to one


# Special tokenizer for social media text
# Does not discard emoticons, mentions, hashtags and punctuation
# a general tokenizer would not do that, but these features are
# important for sentiment classification 
tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)

def tokenize(text):
    return tokenizer.tokenize(normalize_tweet(text))