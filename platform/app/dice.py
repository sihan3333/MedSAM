import numpy as np


def dice(prediction: np.ndarray, annotation: np.ndarray) -> float:
    predicted = np.asarray(prediction) > 0
    corrected = np.asarray(annotation) > 0
    predicted_sum = int(predicted.sum())
    corrected_sum = int(corrected.sum())
    if predicted_sum + corrected_sum == 0:
        return 1.0
    intersection = int(np.logical_and(predicted, corrected).sum())
    return 2 * intersection / (predicted_sum + corrected_sum)
