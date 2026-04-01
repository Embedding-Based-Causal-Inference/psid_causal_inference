from typing import List, Tuple, Optional, Any
import numpy as np
from sklearn.model_selection import KFold
import copy

from src.pipelines.base import BasePipeline

def cross_fit_pipeline(
    pipeline_class: type,
    config: Any,
    W: List[str],
    X: Optional[np.ndarray] = None,
    T: Optional[np.ndarray] = None,
    Y: Optional[np.ndarray] = None,
    n_splits: int = 5,
    random_state: int = 42
) -> np.ndarray:
    """
    Algorithm 1: Cross-fitted representation construction with caching.
    """
    n_samples = len(W)
    R_final = None # Will be initialized on first fold
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(W)):
        W_train = [W[i] for i in train_idx]
        W_test = [W[i] for i in test_idx]
        
        X_train = X[train_idx] if X is not None else None
        X_test = X[test_idx] if X is not None else None
        
        T_train = T[train_idx] if T is not None else None
        Y_train = Y[train_idx] if Y is not None else None
        
        # Instantiate and fit pipeline on training fold only
        pipeline = pipeline_class(config)
        pipeline.fit(W_train, X_train, T_train, Y_train)
        
        # Transform held-out fold
        R_test_unscaled = pipeline.transform(W_test, X_test)
        
        # Standardize R using training-fold mean/variance
        R_train_unscaled = pipeline.transform(W_train, X_train)
        mean = np.mean(R_train_unscaled, axis=0)
        std = np.std(R_train_unscaled, axis=0)
        std[std == 0] = 1.0
        
        R_test_scaled = (R_test_unscaled - mean) / std
        
        if R_final is None:
            R_final = np.zeros((n_samples, R_test_scaled.shape[1]))
            
        R_final[test_idx] = R_test_scaled

    return R_final
