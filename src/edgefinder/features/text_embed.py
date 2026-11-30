"""Sentence embeddings of market questions, computed once and cached.

Uses a small pretrained sentence-transformer (no fine-tuning). The question text is fixed when a
market is created, so embeddings carry no information from after T. Unique questions are embedded
once and stored in data/cache/question_embeddings.parquet; later calls embed only new questions.

    python -m edgefinder.features.text_embed   # embed every question in the dataset
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path

log = logging.getLogger(__name__)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = "data/cache/question_embeddings.parquet"


def _encode(questions: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    emb = model.encode(
        questions, batch_size=256, show_progress_bar=False, normalize_embeddings=True
    )
    return emb.astype(np.float32)


def _load_cache() -> pd.DataFrame:
    path = repo_path(CACHE)
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame({"question": pd.Series(dtype=str), "embedding": pd.Series(dtype=object)})


def embed_questions(questions: pd.Series, update_cache: bool = True) -> np.ndarray:
    """Embedding matrix aligned with `questions` (one row per entry)."""
    q = questions.fillna("").astype(str)
    cache = _load_cache()
    known = set(cache["question"])
    new = sorted(set(q) - known)
    if new:
        log.info("embedding %d new questions", len(new))
        fresh = pd.DataFrame({"question": new, "embedding": list(_encode(new))})
        cache = pd.concat([cache, fresh], ignore_index=True)
        if update_cache:
            path = repo_path(CACHE)
            path.parent.mkdir(parents=True, exist_ok=True)
            cache.to_parquet(path, index=False)
    lookup = dict(zip(cache["question"], cache["embedding"], strict=True))
    return np.stack([np.asarray(lookup[x], dtype=np.float32) for x in q])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg: dict[str, Any] = load_config(args.config)
    df = pd.read_parquet(repo_path(cfg["dataset"]["path"]), columns=["question"])
    emb = embed_questions(df["question"].drop_duplicates())
    log.info("cached %d embeddings of dim %d", len(emb), emb.shape[1])


if __name__ == "__main__":
    main()
