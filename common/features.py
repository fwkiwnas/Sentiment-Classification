# Text features shared by the models of the repo
from sklearn.feature_extraction.text import TfidfVectorizer

from dataset.tweeteval import normalize_tweet, tokenizer

# Generic TF-IDF vectorizer
def make_tfidf(ngram_range=(1, 2), min_df=2, binary=False, use_idf=True):
    return TfidfVectorizer(
        
        preprocessor=normalize_tweet, # custom preprocessing function (dataset/tweeteval.py)
        tokenizer=tokenizer.tokenize, # tweet tokenizer
        token_pattern=None, # disable the default token pattern (we use the custom tokenizer)
        lowercase=False, # lowercasing is done by the tokenizer
                           
        ngram_range=ngram_range, # what features we use (unigram: words, bigram: words + pairs of successive words)
        min_df=min_df, # keep only the tokens thay apear in >=min_df tweets
                           
        binary=binary, # if True: 1 if the tokens apears in tweet, 0 otherwise
        use_idf=use_idf, # if True: multiplies by IDF (rare tokens get greater weights)
        sublinear_tf=True, # tf = 1 + ln(count)
        norm='l2') # normalize its vector to length 1

# Best features found by the tuning of the logistic regression (linear/):
# TF-IDF, unigrams, min_df=2 -> 20,524 features
BEST_TFIDF = dict(ngram_range=(1, 1), min_df=2, binary=False, use_idf=True)