import numpy as np

def confusion_matrix_norm(y_true: list[int], y_pred: list[int], num_classes: int | None = None, normalize: Literal["none", "true", "pred", "all"] = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """

    data_type: type[int | float] = int if normalize=="none" else float
    if not y_true:
        return np.zeros([num_classes or 0, num_classes or 0], dtype=data_type)
    
    y_true: np.ndarray = np.asarray(y_true)
    y_pred: np.ndarray = np.asarray(y_pred) 

    if num_classes is None: # infer from the data
        num_classes: int = max(max(y_true) + 1, max(y_pred) + 1)
    
    output: np.ndarray = np.zeros([num_classes, num_classes], dtype=data_type)

    # Now create an array of counts
    for (i, j) in zip(y_true, y_pred):
        output[i][j] += 1 # Bump up the couns

    if normalize == "none":
        return output
    elif normalize == "true": # Rows sum to one, this is row normalisation, where you normalise over true labels, answering how well we detect each class
        sums: np.ndarray = output.sum(axis=1, keepdims=True) # Sum along axis 0,  collapse the rows
        safe = np.where(sums == 0, 1, sums)
        output = output / safe
    elif normalize == "pred": # Column sum to one, this is column normalisation, where you normalise over true labels, answering how well we detect each class
        sums: np.ndarray = output.sum(axis=0, keepdims=True) # Sum along axis 1
        safe = np.where(sums == 0, 1, sums)
        output = output / safe
    else: # Normalise == all, Gives us a view of error distribution
        total = output.sum()
        output = output / (total if total != 0 else 1)
    return output
