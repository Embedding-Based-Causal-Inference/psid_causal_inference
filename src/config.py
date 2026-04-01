import json
from dataclasses import dataclass, asdict
from typing import List, Optional

@dataclass
class PipelineConfig:
    schema_version: str = "v1"
    note_fields_list: Optional[List[str]] = None
    rounding_rules: str = "nearest_1k"
    
    # Base text embedding
    embedding_model_name: str = "all-MiniLM-L6-v2"
    device: str = "mps" if __import__('torch').backends.mps.is_available() else "cpu"
    pooling: str = "mean"
    max_tokens: int = 512
    batch_size: int = 32
    
    # Reduction 
    reduce_dim: int = 100
    pca_type: str = "pca" # or svd
    
    # Pipeline C: Trajectory
    trajectory_K: int = 3 # Number of prior notes to concatenate
    
    # Pipeline E: Overlap Aware
    lambda_reg: float = 1.0
    gamma_adv: float = 1.0
    overlap_steps: int = 100
    learning_rate: float = 1e-3
    overlap_dim: int = 50
    
    # Pipeline F: Stability InfoNCE
    perturbation_family: str = "synonym_swap"
    perturbation_strength: float = 0.5
    
    # Data & Reproducibility
    random_seed: int = 42
    n_folds: int = 5
    
    def save(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=4)
            
    @classmethod
    def load(self, filepath: str) -> "PipelineConfig":
        with open(filepath, 'r') as f:
            data = json.load(f)
        return PipelineConfig(**data)
