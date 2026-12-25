import numpy as np

def r2_score(y_true: list, y_pred: list) -> float:
    """
    Returns the coefficient of determination as a Python float.
    """
    n = len(y_true)
    # Write code here
    y_true: np.ndarray = np.asarray(y_true)
    y_pred: np.ndarray = np.asarray(y_pred)

    mean_true: float = y_true.sum() / n

    # Unexplained variabels
    residual_sum_of_squares =  ((y_true - y_pred) ** 2).sum() # This is the unexplained variance, mse of observation - model predictions

    total_sum_of_squares = ((y_true - mean_true) ** 2).sum() # This is total variance in the observation

    if total_sum_of_squares == 0: # if every target is the same (therefore no variance)
        if (y_true == y_pred).all():
            return 1.0
        else:
            return 0.0
    return 1 - residual_sum_of_squares / total_sum_of_squares