from typing import List, Optional, Tuple
import numpy as np
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

from src.pipelines.base import BasePipeline
from src.caching import EmbeddingsCache

class PipelineG(BasePipeline):
    """
    Pipeline G: Ensembled Representations
    E.g. Average or Stack + PCA combinations of two distinct sentence transformers.
    """
    def __init__(self, config):
        super().__init__(config)
        self.pca = PCA(n_components=self.config.reduce_dim)
        
        # Define two distinct models
        self.model1_name = "all-MiniLM-L6-v2"
        self.model2_name = "paraphrase-MiniLM-L3-v2"
        
        self.model1 = SentenceTransformer(self.model1_name, device=self.config.device)
        self.model2 = SentenceTransformer(self.model2_name, device=self.config.device)
        self.cache = EmbeddingsCache()
        
    def _get_base_embeddings(self, W: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        cache_key_1 = self.cache._make_key(model=self.model1_name, W_hash=hash(tuple(W)))
        E1 = self.cache.get("base_E", key=cache_key_1)
        if E1 is None:
            E1 = self.model1.encode(W, batch_size=self.config.batch_size, show_progress_bar=False)
            self.cache.set("base_E", E1, key=cache_key_1)
            
        cache_key_2 = self.cache._make_key(model=self.model2_name, W_hash=hash(tuple(W)))
        E2 = self.cache.get("base_E", key=cache_key_2)
        if E2 is None:
            E2 = self.model2.encode(W, batch_size=self.config.batch_size, show_progress_bar=False)
            self.cache.set("base_E", E2, key=cache_key_2)
            
        return E1, E2
        
    def fit(self, W: List[str], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineG":
        E1, E2 = self._get_base_embeddings(W)
        
        # Ensembling via Stack + PCA (as per section 5.7)
        E_stacked = np.hstack([self.l2_normalize(E1), self.l2_normalize(E2)])
        self.pca = PCA(n_components=min(self.config.reduce_dim, E_stacked.shape[0], E_stacked.shape[1])); self.pca.fit(E_stacked)
        return self
        
    def transform(self, W: List[str], X: Optional[np.ndarray] = None) -> np.ndarray:
        E1, E2 = self._get_base_embeddings(W)
        E_stacked = np.hstack([self.l2_normalize(E1), self.l2_normalize(E2)])
        R = self.pca.transform(E_stacked)
        return R
