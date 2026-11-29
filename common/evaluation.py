# Evaluation helpers shared by all the models of the repo
# Every function takes predicted probabilities, so it works for any model
# (scikit-learn: model.predict_proba(X), PyTorch: softmax of the logits)
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, average_precision_score

from dataset.tweeteval import CLASS_NAMES, N_CLASSES

METRICS = ['Precision', 'Recall', 'F1', 'PR-AUC']


# y: true class labels, proba: (n_tweets, N_CLASSES) predicted probabilities
# Returns {(class, metric): score} for every class, plus the macro averages
def evaluate(y, proba):
    pred = proba.argmax(axis=1)                 # predicted class (the most probable) for every tweet
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=range(N_CLASSES), zero_division=0)
    pr_auc = [average_precision_score(y == c, proba[:, c]) for c in range(N_CLASSES)]
    scores = np.array([p, r, f1, pr_auc])       # rows = metrics, columns = classes

    row = {}
    for c, name in enumerate(CLASS_NAMES):
        for m, metric in enumerate(METRICS):
            row[(name, metric)] = scores[m, c]
    for m, metric in enumerate(METRICS):
        row[('Macro', metric)] = scores[m].mean()
    return row


# probas: {model name: probabilities} -> one row per model, all the metrics as columns
def results_table(probas, y):
    return pd.DataFrame({name: evaluate(y, proba) for name, proba in probas.items()}).T


# probas: {split: {model name: probabilities}}, labels: {split: y}
# -> one row per model, one column per split, with a single metric (default: macro-F1)
def summary_table(probas, labels, metric=('Macro', 'F1')):
    return pd.DataFrame({split: {name: evaluate(labels[split], proba)[metric]
                                 for name, proba in probas[split].items()}
                         for split in probas})