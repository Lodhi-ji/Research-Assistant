"""Shared pieces for the eval suite: BM25 baseline, embeddings, ranking metrics, and an LLM rate-limit pacer."""
import asyncio
import math
import re
import time
from collections import Counter, deque
from typing import List, Sequence

import numpy as np

from app.services.llm_service import LLMError

_STOP = set("a an and are as at be by for from has have i in is it its of on or that the this to we with you your our will "
            "can all any not but they their them who what which do does more also into than such".split())


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9+#.]+", (text or "").lower()) if t not in _STOP and len(t) > 1]


class BM25:
    """Plain Okapi BM25 (k1=1.5, b=0.75): the keyword-search baseline."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        toks = [tokenize(d) for d in docs]
        self.tf = [Counter(t) for t in toks]
        self.len = [len(t) for t in toks]
        self.avg = sum(self.len) / max(len(toks), 1)
        n = len(toks)
        df = Counter(t for d in toks for t in set(d))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tf))
        for i, (tf, L) in enumerate(zip(self.tf, self.len)):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[i] = s
        return out


_MODEL = None


def embed(texts: Sequence[str]) -> np.ndarray:
    """Normalized MiniLM embeddings (same model as the production index). Note: MiniLM truncates at 256 tokens."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        from app.config import settings
        _MODEL = SentenceTransformer(settings.embedding_model_name)
    return _MODEL.encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False)


# ---------- metrics ----------
def recall_at(ranked: Sequence[str], target: str, k: int) -> float:
    return float(target in ranked[:k])


def reciprocal_rank(ranked: Sequence[str], target: str, k: int = 10) -> float:
    for i, r in enumerate(ranked[:k], 1):
        if r == target:
            return 1.0 / i
    return 0.0


def ndcg_at(gains_in_rank_order: Sequence[float], all_gains: Sequence[float], k: int) -> float:
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains_in_rank_order[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(all_gains, reverse=True)[:k]))
    return dcg / ideal if ideal > 0 else 0.0


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0):
    """95% bootstrap confidence interval of the mean, so small-sample numbers come with honest error bars."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------- LLM pacing ----------
class Pacer:
    """Keeps estimated input tokens under the provider's tokens-per-minute limit (Groq free tier: 7000 ITPM)."""

    def __init__(self, tokens_per_minute: int = 6000):
        self.tpm = tokens_per_minute
        self.window = deque()

    async def call(self, est_tokens: int, fn, *args, retries: int = 4):
        for attempt in range(retries):
            while True:
                now = time.time()
                while self.window and now - self.window[0][0] > 60:
                    self.window.popleft()
                if sum(t for _, t in self.window) + est_tokens <= self.tpm or not self.window:
                    break
                await asyncio.sleep(2)
            self.window.append((time.time(), est_tokens))
            try:
                return await fn(*args)
            except LLMError as e:
                if e.status_code in (429, 413, 502) and attempt < retries - 1:
                    await asyncio.sleep(20 * (attempt + 1))
                    continue
                raise
