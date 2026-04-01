from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer

from src.pipelines.base import BasePipeline
from src.caching import EmbeddingsCache

class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return (grad_output * -ctx.lambda_), None

class OverlapAwareProjector(nn.Module):
    def __init__(self, input_dim: int, reduced_dim: int, lambda_grad: float = 1.0):
        super().__init__()
        self.P = nn.Linear(input_dim, reduced_dim, bias=False)
        self.T_predictor = nn.Linear(reduced_dim, 1)
        self.Y_predictor = nn.Linear(reduced_dim, 1)
        self.lambda_grad = lambda_grad

    def forward(self, E):
        Z = self.P(E)
        Y_hat = self.Y_predictor(Z)
        Z_rev = GradientReversal.apply(Z, self.lambda_grad)
        T_hat = self.T_predictor(Z_rev)
        
        return Z, Y_hat, T_hat

class PipelineE(BasePipeline):
    """
    Pipeline E: Overlap-Aware Projection
    Learns a projection matrix P that obscures T while predicting Y.
    """
    def __init__(self, config):
        super().__init__(config)
        self.model = SentenceTransformer(self.config.embedding_model_name, device=self.config.device)
        self.cache = EmbeddingsCache()
        self.projector = None
        
    def _get_base_embeddings(self, W: List[str]) -> np.ndarray:
        cache_key = self.cache._make_key(model=self.config.embedding_model_name, W_hash=hash(tuple(W)))
        cached_E = self.cache.get("base_E", key=cache_key)
        if cached_E is not None:
            return cached_E
        E = self.model.encode(W, batch_size=self.config.batch_size, show_progress_bar=False)
        self.cache.set("base_E", E, key=cache_key)
        return E

    def fit(self, W: List[str], X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None, Y: Optional[np.ndarray] = None) -> "PipelineE":
        if T is None or Y is None:
            raise ValueError("Pipeline E requires T and Y during fit.")
            
        E = self._get_base_embeddings(W)
        input_dim = E.shape[1]
        
        self.projector = OverlapAwareProjector(
            input_dim=input_dim, 
            reduced_dim=self.config.overlap_dim,
            lambda_grad=self.config.gamma_adv
        )
        
        optimizer = optim.Adam(self.projector.parameters(), lr=self.config.learning_rate)
        bce_loss = nn.BCEWithLogitsLoss()
        mse_loss = nn.MSELoss()
        
        E_tensor = torch.FloatTensor(E)
        T_tensor = torch.FloatTensor(T).view(-1, 1)
        Y_tensor = torch.FloatTensor(Y).view(-1, 1)
        
        self.projector.train()
        for _ in range(self.config.overlap_steps):
            optimizer.zero_grad()
            
            _, Y_hat, T_hat = self.projector(E_tensor)
            
            loss_T = bce_loss(T_hat, T_tensor)
            loss_Y = mse_loss(Y_hat, Y_tensor)
            
            total_loss = loss_Y + loss_T
            total_loss.backward()
            optimizer.step()
            
        return self

    def transform(self, W: List[str], X: Optional[np.ndarray] = None) -> np.ndarray:
        if self.projector is None:
            raise RuntimeError("Pipeline E must be fit before transform.")
            
        E = self._get_base_embeddings(W)
        E_tensor = torch.FloatTensor(E)
        
        self.projector.eval()
        with torch.no_grad():
            Z = self.projector.P(E_tensor).numpy()
            
        return Z
