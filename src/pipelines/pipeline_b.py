from typing import List, Optional
import numpy as np
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

from src.pipelines.base import BasePipeline
from src.caching import EmbeddingsCache

class PipelineB(BasePipeline):
    """
    Pipeline B: Small Sentence-Transformer Embeddings (Cached)
    """
    def __init__(self, config):
        super().__init__(config)
        self.pca = PCA(n_components=self.config.reduce_dim)
        self.model = SentenceTransformer(self.config.embedding_model_name, device=self.config.device)
        self.cache = EmbeddingsCache()
        
    def _get_base_embeddings(self, W: List[str]) -> np.ndarray:
        # Simple caching per batch for simplicity in this implementation
        # In a real scenario, we'd cache per individual string W_i
        cache_key = self.cache._make_key(
            model=self.config.embedding_model_name,
            W_hash=hash(tuple(W))
        )
        
        cached_E = self.cache.get("base_E", key=cache_key)
        if cached_E is not None:
            return cached_E
            
        E = self.model.encode(W, batch_size=self.config.batch_size, show_progress_bar=False)
        self.cache.set("base_E", E, key=cache_key)
        return E
        
    def fit(self, W: List[str], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineB":
        E = self._get_base_embeddings(W)
        E_tilde = self.l2_normalize(E)
        self.pca = PCA(n_components=min(self.config.reduce_dim, E_tilde.shape[0], E_tilde.shape[1])); self.pca.fit(E_tilde)
        return self
        
    def transform(self, W: List[str], X: Optional[np.ndarray] = None) -> np.ndarray:
        E = self._get_base_embeddings(W)
        E_tilde = self.l2_normalize(E)
        R = self.pca.transform(E_tilde)
        return R
