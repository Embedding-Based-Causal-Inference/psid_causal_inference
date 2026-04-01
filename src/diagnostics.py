import numpy as np
from sklearn.metrics import roc_auc_score
from typing import Tuple

def compute_propensity_diagnostics(T: np.ndarray, e_hat: np.ndarray) -> dict:
    """
    Computes overlap diagnostics as per Section 9.1
    """
    # Extremes: fraction with e_hat < 0.05 or e_hat > 0.95
    extremes_mask = (e_hat < 0.05) | (e_hat > 0.95)
    extremes_frac = np.mean(extremes_mask)
    
    # Effective Sample Size (ESS)
    # weights w_i = T_i / e_hat + (1 - T_i) / (1 - e_hat)
    w_i = np.where(T == 1, 1.0 / (e_hat + 1e-8), 1.0 / (1.0 - e_hat + 1e-8))
    ess = (np.sum(w_i) ** 2) / np.sum(w_i ** 2) if np.sum(w_i ** 2) > 0 else 0
    
    return {
        "extremes_fraction": float(extremes_frac),
        "effective_sample_size": float(ess)
    }

def representational_separability(T: np.ndarray, e_hat: np.ndarray) -> float:
    """
    Section 9.2: Computes AUC. 
    AUC near 0.5 suggests good overlap. High AUC suggests separation.
    """
    try:
        return float(roc_auc_score(T, e_hat))
    except ValueError:
        return 0.5 # if T is all one class

def perturbation_sensitivity(base_R: np.ndarray, perturbed_R: np.ndarray) -> dict:
    """
    Section 10.1: computes delta_i = || \phi(W_tilde) - \phi(W) ||^2
    """
    diffs = np.sum((base_R - perturbed_R)**2, axis=1)
    return {
        "mean_delta": float(np.mean(diffs)),
        "median_delta": float(np.median(diffs))
    }
