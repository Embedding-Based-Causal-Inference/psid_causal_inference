from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

from src.pipelines.base import BasePipeline
from src.caching import EmbeddingsCache

class InfoNCEProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, E):
        return self.head(E)

class PipelineF(BasePipeline):
    """
    Pipeline F: Stability-Tuned Embeddings (Contrastive Invariance)
    Assumes W is provided as a list of tuples with augmented texts: (W_aug1, W_aug2)
    """
    def __init__(self, config):
        super().__init__(config)
        self.pca = PCA(n_components=self.config.reduce_dim)
        self.model = SentenceTransformer(self.config.embedding_model_name, device=self.config.device)
        self.cache = EmbeddingsCache()
        self.projector = None
        
    def _get_base_embeddings(self, W_tuples: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        W_aug1 = [w[0] for w in W_tuples]
        W_aug2 = [w[1] for w in W_tuples]
        
        cache_key_1 = self.cache._make_key(model=self.config.embedding_model_name, type="aug1", W_hash=hash(tuple(W_aug1)))
        cache_key_2 = self.cache._make_key(model=self.config.embedding_model_name, type="aug2", W_hash=hash(tuple(W_aug2)))
        
        E_aug1 = self.cache.get("base_E", key=cache_key_1)
        if E_aug1 is None:
            E_aug1 = self.model.encode(W_aug1, batch_size=self.config.batch_size, show_progress_bar=False)
            self.cache.set("base_E", E_aug1, key=cache_key_1)
            
        E_aug2 = self.cache.get("base_E", key=cache_key_2)
        if E_aug2 is None:
            E_aug2 = self.model.encode(W_aug2, batch_size=self.config.batch_size, show_progress_bar=False)
            self.cache.set("base_E", E_aug2, key=cache_key_2)
            
        return E_aug1, E_aug2
        
    def _info_nce_loss(self, z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5):
        # Normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        batch_size = z1.shape[0]
        # Cosine similarity matrix
        sim_matrix = torch.matmul(z1, z2.T) / temperature
        
        # Labels are diagonal elements
        labels = torch.arange(batch_size, device=sim_matrix.device)
        loss = F.cross_entropy(sim_matrix, labels)
        return loss

    def fit(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineF":
        E_aug1, E_aug2 = self._get_base_embeddings(W_tuples)
        
        input_dim = E_aug1.shape[1]
        self.projector = InfoNCEProjector(input_dim, input_dim).to(self.config.device)
        
        optimizer = optim.Adam(self.projector.parameters(), lr=1e-3)
        
        E1_tensor = torch.FloatTensor(E_aug1).to(self.config.device)
        E2_tensor = torch.FloatTensor(E_aug2).to(self.config.device)
        
        # Fine-tune the projection head
        self.projector.train()
        for _ in range(50):
            optimizer.zero_grad()
            
            z1 = self.projector(E1_tensor)
            z2 = self.projector(E2_tensor)
            
            loss = self._info_nce_loss(z1, z2)
            loss.backward()
            optimizer.step()
            
        # Refine E_aug1 representing the 'main' view and run PCA
        self.projector.eval()
        with torch.no_grad():
            E_refined_tilde = self.l2_normalize(self.projector(E1_tensor).cpu().numpy())
            
        self.pca = PCA(n_components=min(self.config.reduce_dim, E_refined_tilde.shape[0], E_refined_tilde.shape[1])); self.pca.fit(E_refined_tilde)
        return self

    def transform(self, W_tuples: List[Tuple[str, str]], X: Optional[np.ndarray] = None) -> np.ndarray:
        if self.projector is None:
            raise RuntimeError("Pipeline F must be fit before transform.")
            
        # Inference usually happens on one view (e.g. W_aug1 original text)
        E_aug1, _ = self._get_base_embeddings(W_tuples)
        E_tensor = torch.FloatTensor(E_aug1).to(self.config.device)
        
        self.projector.eval()
        with torch.no_grad():
            E_refined_tilde = self.l2_normalize(self.projector(E_tensor).cpu().numpy())
            
        R = self.pca.transform(E_refined_tilde)
        return R
