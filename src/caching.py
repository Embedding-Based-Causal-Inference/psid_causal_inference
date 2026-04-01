import hashlib
import json
import os
import pickle
from typing import Any, Dict

class EmbeddingsCache:
    """
    Handles caching intermediate representations to disk.
    key = (HHID, t, schema_v, model_name, pooling, dim, seed)
    """
    def __init__(self, cache_dir: str = "embeddings_cache"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def _make_key(self, **kwargs) -> str:
        # Create a deterministic hash from kwargs
        key_str = json.dumps(kwargs, sort_keys=True)
        return hashlib.md5(key_str.encode('utf-8')).hexdigest()
        
    def _get_path(self, prefix: str, key_hash: str) -> str:
        return os.path.join(self.cache_dir, f"{prefix}_{key_hash}.pkl")
        
    def get(self, prefix: str, **kwargs) -> Any:
        key_hash = self._make_key(**kwargs)
        path = self._get_path(prefix, key_hash)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
        return None
        
    def set(self, prefix: str, value: Any, **kwargs):
        key_hash = self._make_key(**kwargs)
        path = self._get_path(prefix, key_hash)
        with open(path, 'wb') as f:
            pickle.dump(value, f)
