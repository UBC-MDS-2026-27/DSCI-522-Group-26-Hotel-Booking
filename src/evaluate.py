from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(model, X, y, threshold=0.5):
    """Evaluate a fitted binary classifier on a labelled dataset.

    Probabilities for the positive class (column 1 of ``predict_proba``)
    are converted to hard predictions using ``threshold``. Accuracy,
    precision, recall and F1 are computed from those predictions, while
    ROC AUC and average precision are computed from the probabilities and
    so do not depend on ``threshold``.

    Parameters
    ----------
    model : object
        Fitted binary classifier that implements ``predict_proba``.
    X : array-like of shape (n_samples, n_features)
        Input samples, in the format expected by ``model``.
    y : array-like of shape (n_samples,)
        True binary labels, encoded as 0 (negative) and 1 (positive).
    threshold : float, default=0.5
        Samples with a positive-class probability greater than or equal to
        this value are predicted as positive.

    Returns
    -------
    dict of str to float
        Scores under the keys ``"accuracy"``, ``"precision"``,
        ``"recall"``, ``"f1"``, ``"roc_auc"`` and
        ``"average_precision"``.

    Notes
    -----
    Precision and F1 are reported as 0 when they are undefined, such as
    when there are no positive predictions and, for F1, no positive
    labels. ``y`` should contain both classes; otherwise ROC AUC is
    undefined and the other metrics may be misleading.
    """
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba),
            "average_precision": average_precision_score(y, proba)}