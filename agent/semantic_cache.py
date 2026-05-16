"""Semantic Cache for Hermes Agent.

Caches LLM responses based on semantic similarity of prompts using Redis and embeddings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Optional, Tuple

import numpy as np
import redis
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class SemanticCache:
    """Redis-backed semantic cache with embedding similarity search."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        similarity_threshold: float = 0.85,
        ttl_seconds: int = 3600,
        max_entries: int = 10000,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.redis_url = redis_url
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.embedding_model_name = embedding_model
        self._redis: Optional[redis.Redis] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._embedding_dim: Optional[int] = None
        self._key_prefix = "semantic_cache"

        self._connect()
        self._load_embedder()

    def _connect(self) -> None:
        """Initialize Redis connection."""
        try:
            self._redis = redis.from_url(self.redis_url, decode_responses=False)
            self._redis.ping()
            logger.info(f"Connected to Redis at {self.redis_url}")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}. Semantic cache disabled.")
            self._redis = None

    def _load_embedder(self) -> None:
        """Load the sentence transformer model."""
        try:
            self._embedder = SentenceTransformer(self.embedding_model_name)
            # Get embedding dimension by encoding a dummy string
            dummy_emb = self._embedder.encode(["dummy"])
            self._embedding_dim = dummy_emb.shape[1]
            logger.info(
                f"Loaded embedding model {self.embedding_model_name} "
                f"(dim={self._embedding_dim})"
            )
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._embedder = None
            self._embedding_dim = None

    def _make_key(self, prompt: str) -> str:
        """Generate a deterministic key for the prompt (for exact match fallback)."""
        # Use SHA256 of prompt to avoid collisions
        hash_obj = hashlib.sha256(prompt.encode("utf-8"))
        return f"{self._key_prefix}:exact:{hash_obj.hexdigest()}"

    def _store_embedding(
        self, key: str, embedding: np.ndarray, response: str
    ) -> None:
        """Store embedding and response in Redis."""
        r = self._get_redis()
        if r is None:
            return

        # Store as hash: embedding (bytes), response (str), timestamp (int)
        data = {
            "embedding": embedding.astype(np.float32).tobytes(),
            "response": response,
            "timestamp": str(int(time.time())),
        }
        try:
            r.hset(key, mapping=data)
            r.expire(key, self.ttl_seconds)
            # Optional: enforce max entries by removing oldest (requires tracking)
        except Exception as e:
            logger.debug(f"Failed to store cache entry: {e}")

    def _get_embedding(self, key: str) -> Optional[Tuple[np.ndarray, str, int]]:
        """Retrieve embedding, response, and timestamp from Redis."""
        r = self._get_redis()
        if r is None:
            return None

        try:
            data = r.hgetall(key)
            if not data:
                return None

            embedding_bytes = data.get(b"embedding")
            response = data.get(b"response", b"").decode("utf-8")
            timestamp_str = data.get(b"timestamp", b"0").decode("utf-8")

            if embedding_bytes is None or not response:
                return None

            embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
            # Reshape to 1D vector
            embedding = embedding.reshape(-1)
            timestamp = int(timestamp_str)

            return embedding, response, timestamp
        except Exception as e:
            logger.debug(f"Failed to retrieve cache entry: {e}")
            return None

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def get(self, prompt: str) -> Optional[str]:
        """
        Get cached response for prompt based on semantic similarity.
        Returns None if no similar entry found or cache unavailable.
        """
        if self._get_redis() is None or self._get_embedder() is None:
            return None

        # First, try exact match for speed
        exact_key = self._make_key(prompt)
        exact_data = self._get_embedding(exact_key)
        if exact_data is not None:
            _, response, timestamp = exact_data
            # Optionally check TTL manually (Redis expiration handles it)
            logger.debug("Semantic cache hit (exact match)")
            return response

        # Compute embedding for the prompt
        try:
            prompt_emb = self._embedder.encode([prompt])[0]
        except Exception as e:
            logger.debug(f"Failed to encode prompt: {e}")
            return None

        # Scan all keys for similarity (inefficient but works for small caches)
        # For production, use Redis vector search (RediSearch) or maintain an index.
        r = self._get_redis()
        if r is None:
            return None

        try:
            # Get all keys matching our prefix (exclude exact key pattern if desired)
            pattern = f"{self._key_prefix}:*"
            keys = []
            cursor = 0
            while True:
                cursor, partial_keys = r.scan(
                    cursor=cursor, match=pattern, count=100
                )
                keys.extend(partial_keys)
                if cursor == 0:
                    break

            best_similarity = 0.0
            best_response = None

            for key in keys:
                # Skip exact key (already checked) and non-hash keys
                if key == exact_key:
                    continue
                data = self._get_embedding(key.decode("utf-8"))
                if data is None:
                    continue
                emb, response, _ = data
                sim = self._cosine_similarity(prompt_emb, emb)
                if sim > best_similarity:
                    best_similarity = sim
                    best_response = response

            if best_similarity >= self.similarity_threshold:
                logger.debug(
                    f"Semantic cache hit (similarity={best_similarity:.3f})"
                )
                return best_response
            else:
                logger.debug(
                    f"Semantic cache miss (best similarity={best_similarity:.3f})"
                )
                return None
        except Exception as e:
            logger.debug(f"Error during semantic cache lookup: {e}")
            return None

    def set(self, prompt: str, response: str) -> None:
        """Store prompt-response pair in cache."""
        if self._get_redis() is None or self._get_embedder() is None:
            return

        # Compute embedding
        try:
            prompt_emb = self._embedder.encode([prompt])[0]
        except Exception as e:
            logger.debug(f"Failed to encode prompt for caching: {e}")
            return

        # Store with exact key
        exact_key = self._make_key(prompt)
        self._store_embedding(exact_key, prompt_emb, response)

        # Optional: also store under a similarity-friendly key? Not needed.

    def invalidate(self, pattern: str = "*") -> None:
        """Invalidate cache entries matching pattern."""
        r = self._get_redis()
        if r is None:
            return

        try:
            full_pattern = f"{self._key_prefix}:{pattern}"
            cursor = 0
            deleted = 0
            while True:
                cursor, keys = r.scan(cursor=cursor, match=full_pattern, count=100)
                if keys:
                    deleted += r.delete(*keys)
                if cursor == 0:
                    break
            logger.info(f"Invalidated {deleted} cache entries matching {pattern}")
        except Exception as e:
            logger.debug(f"Failed to invalidate cache: {e}")

    def clear(self) -> None:
        """Clear all cache entries for this tenant."""
        self.invalidate("*")

    def stats(self) -> dict:
        """Return cache statistics."""
        r = self._get_redis()
        if r is None:
            return {"enabled": False, "reason": "Redis unavailable"}

        try:
            pattern = f"{self._key_prefix}:*"
            cursor = 0
            count = 0
            while True:
                cursor, keys = r.scan(cursor=cursor, match=pattern, count=100)
                count += len(keys)
                if cursor == 0:
                    break
            return {
                "enabled": True,
                "entries": count,
                "model": self.embedding_model_name,
                "similarity_threshold": self.similarity_threshold,
                "ttl_seconds": self.ttl_seconds,
            }
        except Exception as e:
            logger.debug(f"Failed to get cache stats: {e}")
            return {"enabled": False, "reason": str(e)}