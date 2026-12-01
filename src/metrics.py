# Another mini library, this time for the "stop" threshold and the stop metrics
# Notebooks 5, 6 and 7 all use these so the threshold gets applied exactly the same way every time
import numpy as np

from src import config
from src.features import model4Scores


# Gives back a model's score for every word on every clip, plus the words in the same order as the columns
# The logistic regression models (and the dummy) give probabilities. Model 4 is the dictionary saved by
# notebook 4 and gives the ridge's raw scores instead, which aren't probabilities and can be negative
def wordScores(model, features):
    # Basically acounting for model 4
    if isinstance(model, dict):
        scores = model4Scores(model, features)
        words = model["ridge"].classes_
    else:
        scores = model.predict_proba(features)
        words = model.classes_

    return scores, np.array(words)


# Calls a clip "stop" if its stop score is at least the threshold, otherwise it gets the best of the other 9 words
def applyThreshold(scores, words, threshold):
    stopColumn = list(words).index(config.TARGET_WORD)

    # Taking stop out of the list so argmax picks the best other word
    otherScores = scores.copy()
    otherScores[:, stopColumn] = -np.inf
    predictions = words[np.argmax(otherScores, axis=1)]

    saysStop = scores[:, stopColumn] >= threshold
    predictions[saysStop] = config.TARGET_WORD

    return predictions


# Share of the real "stop" clips that didn't get called "stop", this is the headline number
def stopMissRate(trueWords, predictions):
    isStop = trueWords == config.TARGET_WORD
    missed = predictions[isStop] != config.TARGET_WORD
    return missed.mean()


# Share of all the other clips that wrongly got called "stop", the price of missing fewer
def falseStopRate(trueWords, predictions):
    notStop = trueWords != config.TARGET_WORD
    calledStop = predictions[notStop] == config.TARGET_WORD
    return calledStop.mean()
