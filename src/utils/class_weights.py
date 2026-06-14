from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import torch

def get_class_weights(labels):
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    return torch.tensor(weights, dtype=torch.float)