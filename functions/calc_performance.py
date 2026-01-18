from sklearn import metrics

def calc_performance(prediction, 
                     label
                     ) -> dict:
    """
    Calculates performance scores for prediction and label.

    :param prediction [array]: Prediction by model
    :param label [array]: Ground truth
    """

    scores = {}
    prediction = prediction > 0
    label = label > 0

    f1 = metrics.f1_score(label, prediction, average='binary')
    IoU = metrics.jaccard_score(label, prediction, average='binary')
    precision = metrics.precision_score(label, prediction, average='binary')
    recall = metrics.recall_score(label, prediction, average='binary')

    scores['f1_score'] = f1
    scores['IoU'] = IoU
    scores['precision'] = precision
    scores['recall'] = recall

    return scores