from typing import List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from src.pipelines.base import BasePipeline

class PipelineA(BasePipeline):
    """
    Pipeline A: Template Text + TF-IDF (Fast Baseline)
    """
    def __init__(self, config):
        super().__init__(config)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.95,
            max_features=20000 # cap vocabulary
        )
        self.svd = None
        
    def fit(self, W: List[str], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineA":
        if len(W) < 6:
            self.vectorizer.min_df = 1
            self.vectorizer.max_df = 1.0
        V = self.vectorizer.fit_transform(W)
        
        # Ensure we don't ask for more components than features/samples
        n_comp = min(self.config.reduce_dim, V.shape[1] - 1, V.shape[0] - 1)
        # SVD requires n_components strictly less than n_features
        if n_comp < 1: n_comp = 1
        
        self.svd = TruncatedSVD(n_components=n_comp)
        self.svd.fit(V)
        return self
        
    def transform(self, W: List[str], X: Optional[np.ndarray] = None) -> np.ndarray:
        V = self.vectorizer.transform(W)
        R = self.svd.transform(V)
        print(R)
        return R
