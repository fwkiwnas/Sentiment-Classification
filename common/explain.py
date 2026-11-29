# LIME explanations for any model of the repo
# LIME only needs a function from lists of texts to class probabilities
# every model is wrapped into such a function with make_text_predictor
from lime.lime_text import LimeTextExplainer
from nltk.tokenize import TweetTokenizer

from dataset.tweeteval import CLASS_NAMES, normalize_tweet

SEED = 2026

# Words of the tweet are the tokens of the TweetTokenizer
# case preserved, so the heat-map shows the original tweet
explainer = LimeTextExplainer(class_names=CLASS_NAMES,
                              split_expression=TweetTokenizer().tokenize,
                              bow=True, random_state=SEED)

 
# featurize: function, list of texts -> model input (e.g. vectorizer.transform)
# predict:   function, model input -> probabilities (e.g. final_lr.predict_proba)
# It returns a new function that, given texts, runs featurize and then predict.
def make_text_predictor(featurize, predict):
    return lambda texts: predict(featurize(list(texts)))


# Explains the predicted class of one tweet
def explain(text, predict_fn, true_label=None, num_features=8):
    text = normalize_tweet(text) # custom tweet normalizer
    pred = predict_fn([text]).argmax(axis=1)[0]
    exp = explainer.explain_instance(text, predict_fn, num_features=num_features, labels=[pred])
    true = f'true: {CLASS_NAMES[true_label]} | ' if true_label is not None else ''
    print(f'{true}predicted: {CLASS_NAMES[pred]}')
    exp.show_in_notebook(text=True)
    return exp, pred


# Explains the same tweet X[i] with every model of predictors = {model name: predict_fn}
def compare_explanations(i, predictors, X, y):
    print(f'[{i}] {X[i]}')
    for name, predict_fn in predictors.items():
        print(f'\n=== {name} ===')
        explain(X[i], predict_fn, true_label=y[i])