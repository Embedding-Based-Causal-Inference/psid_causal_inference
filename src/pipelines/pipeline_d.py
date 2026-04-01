from typing import List, Optional, Tuple
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sentence_transformers import SentenceTransformer
from scipy.special import softmax

from src.pipelines.base import BasePipeline
from src.caching import EmbeddingsCache

class PipelineD_Base(BasePipeline):
    """
    Base class for Pipeline D variations.
    Assumes W is provided as a list of tuples: (W_work, W_household)
    """
    def __init__(self, config):
        super().__init__(config)
        self.pca = PCA(n_components=self.config.reduce_dim)
        self.model = SentenceTransformer(self.config.embedding_model_name, device=self.config.device)
        self.cache = EmbeddingsCache()
        
    def _get_base_embeddings(self, W_tuples: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        W_work = [w[0] for w in W_tuples]
        W_household = [w[1] for w in W_tuples]
        
        cache_key_w = self.cache._make_key(model=self.config.embedding_model_name, type="work", W_hash=hash(tuple(W_work)))
        cache_key_h = self.cache._make_key(model=self.config.embedding_model_name, type="house", W_hash=hash(tuple(W_household)))
        
        E_work = self.cache.get("base_E", key=cache_key_w)
        if E_work is None:
            E_work = self.model.encode(W_work, batch_size=self.config.batch_size, show_progress_bar=False)
            self.cache.set("base_E", E_work, key=cache_key_w)
            
        E_household = self.cache.get("base_E", key=cache_key_h)
        if E_household is None:
            E_household = self.model.encode(W_household, batch_size=self.config.batch_size, show_progress_bar=False)
            self.cache.set("base_E", E_household, key=cache_key_h)
            
        return E_work, E_household

class PipelineD1(PipelineD_Base):
    """
    Pipeline D1: Concatenation
    """
    def __init__(self, config):
        super().__init__(config)
        self.pca = PCA(n_components=self.config.reduce_dim)
        
    def fit(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineD1":
        E_work, E_household = self._get_base_embeddings(W_tuples)
        E_concat = np.hstack([self.l2_normalize(E_work), self.l2_normalize(E_household)])
        self.pca = PCA(n_components=min(self.config.reduce_dim, E_concat.shape[0], E_concat.shape[1])); self.pca.fit(E_concat)
        return self
        
    def transform(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None) -> np.ndarray:
        E_work, E_household = self._get_base_embeddings(W_tuples)
        E_concat = np.hstack([self.l2_normalize(E_work), self.l2_normalize(E_household)])
        R = self.pca.transform(E_concat)
        return R

class PipelineD2(PipelineD_Base):
    """
    Pipeline D2: Learned linear fusion
    Fits Z_i = A_1 E_work + A_2 E_household to predict Y using Ridge regression for simplicity
    (As an implementation of the proxy objective with ridge regularization)
    """
    def __init__(self, config):
        super().__init__(config)
        self.ridge = Ridge(alpha=1.0)
        
    def fit(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineD2":
        E_work, E_household = self._get_base_embeddings(W_tuples)
        E_concat = np.hstack([E_work, E_household])
        if Y is not None:
            self.ridge.fit(E_concat, Y)
        return self
        
    def transform(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None) -> np.ndarray:
        E_work, E_household = self._get_base_embeddings(W_tuples)
        # Using Ridge weights as A_1 and A_2
        if hasattr(self.ridge, 'coef_'):
            d0 = E_work.shape[1]
            A1 = self.ridge.coef_[:d0]
            A2 = self.ridge.coef_[d0:]
            Z = E_work * A1 + E_household * A2
        else:
            # Fallback if Y was not provided during fit
            Z = E_work + E_household
        return Z

class PipelineD3(PipelineD_Base):
    """
    Pipeline D3: Attention over views
    """
    def __init__(self, config):
        super().__init__(config)
        self.g = MLPRegressor(hidden_layer_sizes=(32,), max_iter=200, random_state=self.config.random_seed)
        
    def fit(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineD3":
        E_work, E_household = self._get_base_embeddings(W_tuples)
        E_stacked = np.vstack([E_work, E_household])
        
        # Train lightweight scorer g(.) on Y if available, else auto-encoder target
        target = np.tile(Y, 2) if Y is not None else E_stacked.mean(axis=1)
        self.g.fit(E_stacked, target)
        return self
        
    def transform(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None) -> np.ndarray:
        E_work, E_household = self._get_base_embeddings(W_tuples)
        
        score_work = self.g.predict(E_work).reshape(-1, 1)
        score_household = self.g.predict(E_household).reshape(-1, 1)
        
        scores = np.hstack([score_work, score_household])
        alphas = softmax(scores, axis=1) # Shape: (N, 2)
        
        alpha_work = alphas[:, 0].reshape(-1, 1)
        alpha_house = alphas[:, 1].reshape(-1, 1)
        
        R = alpha_work * E_work + alpha_house * E_household
        return R
