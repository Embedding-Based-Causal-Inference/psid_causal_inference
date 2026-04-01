from typing import List, Optional, Tuple, Any
import numpy as np

class BasePipeline:
    """
    Interface for embedding pipelines that can be cross-fitted.
    """
    def __init__(self, config):
        self.config = config
        
    def fit(self, W: List[str], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "BasePipeline":
        """
        Fit the vectorizers, PCA, fusion/projection parameters on the training fold only.
        """
        pass
        
    def transform(self, W: List[str], X: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transform the held-out fold to compute R_i using the fitted parameters.
        Returns unstandardized R_i.
        """
        pass
        
    def l2_normalize(self, E: np.ndarray) -> np.ndarray:
        """
        1. L2 Normalize Transformer embeddings before PCA: E_tilde = E / ||E||_2
        """
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        # Avoid division by zero
        norms[norms == 0] = 1.0
        return E / norms
