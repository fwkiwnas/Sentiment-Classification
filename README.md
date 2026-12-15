# Sentiment Classification of Tweets

Three-class sentiment classification (**Negative / Neutral / Positive**) of English tweets,
solved with increasingly complex models on the same data, preprocessing and evaluation,
so that the architectures can be compared directly.

| Model | Folder | Test macro-F1 | Test macro PR-AUC |
|---|---|---|---|
| Majority baseline | – | 0.217 | 0.333 |
| Logistic regression (TF-IDF) | [linear/](linear/) | 0.589 | 0.638 |
| MLP (TF-IDF + SVD) | [mlp/](mlp/) | 0.557 | 0.611 |
| MLP (GloVe centroids) | [mlp/](mlp/) | 0.597 | 0.679 |
| BiGRU + self-attention (GloVe) | [rnn/](rnn/) | **0.632** | **0.716** |
| Residual CNN (GloVe) | [cnn/](cnn/) | 0.630 | 0.712 |
| Residual CNN + char embeddings | [cnn/](cnn/) | 0.621 | 0.707 |

Hyperparameters are always selected on the validation set; test scores are computed once, at the end.

## Dataset

Everything about the data is in [dataset/](dataset/):
- [`tweeteval.py`](dataset/tweeteval.py): download, loading, cleaning and preprocessing, imported by every model notebook
- [`dataset_analysis.ipynb`](dataset/dataset_analysis.ipynb): the statistics, figures and examples of this page
- `raw/`: the original files

### Cleaning

The training set contains 45,615 tweets. 3 texts appear with conflicting labels (6 rows, all removed)
and 26 rows are exact duplicates (removed), leaving **45,583** training tweets.
Validation and test contain no duplicates, and no tweet appears in more than one split.

### Statistics

| Split | Tweets | Negative % | Neutral % | Positive % | Avg length (tokens) | Vocabulary | Tokens unseen in train % | Tweets with `@user` % | Tweets with hashtag % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 45,583 | 15.6 | 45.3 | 39.1 | 21.8 | 49,096 | – | 29.4 | 18.7 |
| val | 2,000 | 15.6 | 43.4 | 40.9 | 22.0 | 7,589 | 2.8 | 31.0 | 17.8 |
| test | 12,284 | 32.3 | 48.3 | 19.3 | 17.2 | 23,602 | 10.6 | 40.7 | 39.2 |

<p align="center">
  <img src="dataset/class_distribution.png" width="48%">
  <img src="dataset/tweet_length.png" width="48%">
</p>

**The test set follows a different distribution.** Train and validation are very similar, but the test set
has twice as many negative tweets and half as many positive ones, shorter tweets, twice as many hashtags,
and 10.6% of its tokens never appear in the training set (vs 2.8% for validation).
Validation scores therefore overestimate test scores, and models that depend less on the exact training
vocabulary (e.g. pretrained word embeddings) are expected to transfer better to the test set.

### Preprocessing

1. **Normalization** (`normalize_tweet`): remaining usernames → `@user`; escape sequences written as text
   (`’`, `\"`) and HTML entities (`&amp;`) are fixed; double quotes are removed;
   negations are split (`can't` → `can not`, `don't` → `do not`) so that `not` becomes a separate token.
2. **Tokenization**: NLTK `TweetTokenizer`, which keeps emoticons, hashtags, mentions and punctuation,
   lowercases, and shortens elongated words (`Likeeeeeeee` → `likeee`).

Stopwords and punctuation are kept: tokens such as `not`, `!` or `:(` carry sentiment.

```
original:   Super excited for homecoming Saturday with Monroe! :D my new nephew is here but I can’t see him :(
normalized: Super excited for homecoming Saturday with Monroe! :D my new nephew is here but I can not see him :(
tokens:     ['super', 'excited', 'for', 'homecoming', 'saturday', 'with', 'monroe', '!', ':D', 'my', 'new',
             'nephew', 'is', 'here', 'but', 'i', 'can', 'not', 'see', 'him', ':(']
```

### Evaluation

Per-class precision, recall, F1 and PR-AUC (average precision), plus their macro averages, on all three splits.
Because the classes are imbalanced, validation macro-F1 is the model-selection criterion.

