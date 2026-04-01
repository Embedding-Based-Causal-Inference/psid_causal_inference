from typing import List, Optional
import numpy as np
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

from src.pipelines.base import BasePipeline
from src.caching import EmbeddingsCache

class PipelineC(BasePipeline):
    """
    Pipeline C: Trajectory Embeddings (Concatenate Prior Notes)
    For this implementation, we assume W is already provided as the concatenated trajectory.
    W_traj_i = "[WAVE t-K] ... [WAVE t-K+1] ... [WAVE t-1] ..."
    """
    def __init__(self, config):
        super().__init__(config)
        self.pca = PCA(n_components=self.config.reduce_dim)
        self.model = SentenceTransformer(self.config.embedding_model_name, device=self.config.device)
        self.cache = EmbeddingsCache()
        
    def _get_base_embeddings(self, W_traj: List[str]) -> np.ndarray:
        cache_key = self.cache._make_key(
            model=self.config.embedding_model_name,
            type="traj",
            W_hash=hash(tuple(W_traj))
        )
        
        cached_E = self.cache.get("base_E", key=cache_key)
        if cached_E is not None:
            return cached_E
            
        E = self.model.encode(W_traj, batch_size=self.config.batch_size, show_progress_bar=False)
        self.cache.set("base_E", E, key=cache_key)
        return E
        
    def fit(self, W: List[str], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineC":
        # W is assumed to be W_traj
        E = self._get_base_embeddings(W)
        E_tilde = self.l2_normalize(E)
        self.pca = PCA(n_components=min(self.config.reduce_dim, E_tilde.shape[0], E_tilde.shape[1])); self.pca.fit(E_tilde)
        return self
        
    def transform(self, W: List[str], X: Optional[np.ndarray] = None) -> np.ndarray:
        E = self._get_base_embeddings(W)
        E_tilde = self.l2_normalize(E)
        R = self.pca.transform(E_tilde)
        return R
