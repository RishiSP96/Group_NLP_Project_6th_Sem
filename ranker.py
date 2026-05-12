"""
ranker.py  ── DEBUG BUILD
──────────────────────────
Semantic ranking using local SentenceTransformer embeddings.

DEBUG additions vs. original:
  • Prints a full table of raw cosine similarity scores BEFORE any
    budget penalty is applied, so you can see exactly what the model sees.
  • Warns if scores are suspiciously low (possible model/input mismatch).
  • Detailed per-product breakdown with penalty annotation.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Optional

_model: Optional[SentenceTransformer] = None
_MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[Ranker] Loading model '{_MODEL_NAME}' (first run downloads ~22 MB) …")
        _model = SentenceTransformer(_MODEL_NAME)
        print(f"[Ranker] Model loaded ✓")
    return _model


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _product_text(product: dict) -> str:
    parts = [product.get("title", "")]
    if product.get("platform"):
        parts.append(f"sold on {product['platform']}")
    if product.get("price"):
        parts.append(f"price ₹{product['price']}")
    return " | ".join(filter(None, parts))


def rank_products(
    query: str,
    products: list[dict],
    budget_inr: Optional[int] = None,
    budget_penalty: float = 0.25,
    top_k: int = 15,
) -> list[dict]:
    """
    Rank products by semantic similarity, with full debug logging.
    No minimum-threshold filter — ALL products are returned (up to top_k)
    so you can see if the problem is scores being too low.
    """
    print(f"\n[Ranker] ── Semantic Ranking ────────────────────────────────")
    print(f"[Ranker] Query: {query!r}")
    print(f"[Ranker] Products to rank: {len(products)}")
    print(f"[Ranker] Budget: ₹{budget_inr}  Penalty multiplier: {budget_penalty}")

    if not products:
        print("[Ranker] ⚠️  No products to rank — returning empty list")
        return []

    model = _get_model()

    # Embed query
    query_vec: np.ndarray = model.encode(query, convert_to_numpy=True)
    print(f"[Ranker] Query embedding shape: {query_vec.shape}")

    # Build text representations and embed in batch
    texts = [_product_text(p) for p in products]
    print(f"[Ranker] Sample product text: {texts[0][:100]!r}")
    product_vecs: np.ndarray = model.encode(texts, convert_to_numpy=True, batch_size=32)
    print(f"[Ranker] Product embeddings shape: {product_vecs.shape}")

    # ── Raw similarity table (printed BEFORE any penalty) ──────────────
    print(f"\n[Ranker] ── Raw cosine similarity scores (NO penalty applied) ──")
    print(f"  {'#':>3}  {'Score':>6}  {'Price':>7}  Title")
    print(f"  {'─'*3}  {'─'*6}  {'─'*7}  {'─'*50}")

    raw_scores: list[float] = []
    for idx, (product, vec) in enumerate(zip(products, product_vecs), 1):
        sim = _cosine_similarity(query_vec, vec)
        raw_scores.append(sim)
        price_str = f"₹{product['price']:,}" if product.get("price") else "N/A"
        print(f"  {idx:>3}  {sim:>6.4f}  {price_str:>7}  {product.get('title', '')[:55]}")

    # Diagnostics
    if raw_scores:
        max_s, min_s, avg_s = max(raw_scores), min(raw_scores), sum(raw_scores)/len(raw_scores)
        print(f"\n[Ranker] Score stats → max={max_s:.4f}  min={min_s:.4f}  avg={avg_s:.4f}")
        if max_s < 0.15:
            print("[Ranker] ⚠️  WARNING: All scores are very low (<0.15).")
            print("[Ranker]    This usually means product titles are very short/uninformative,")
            print("[Ranker]    or the model is mismatched with the language of the titles.")
        elif max_s < 0.30:
            print("[Ranker] ℹ️  Scores are modest (0.15–0.30) — ranking will still work.")

    # ── Apply budget penalty and collect final scores ───────────────────
    print(f"\n[Ranker] ── Final scores (after budget penalty) ──")
    scored: list[dict] = []
    for product, vec, raw_sim in zip(products, product_vecs, raw_scores):
        sim = raw_sim
        price = product.get("price")
        penalised = False

        if budget_inr and price and price > budget_inr:
            sim *= budget_penalty
            penalised = True

        penalty_note = f"  ← penalised (₹{price:,} > ₹{budget_inr:,})" if penalised else ""
        print(f"  {sim:.4f}  {product.get('title', '')[:55]}{penalty_note}")

        scored.append({**product, "score": round(sim, 4)})

    # Sort and trim
    scored.sort(key=lambda x: x["score"], reverse=True)
    result = scored[:top_k]

    print(f"\n[Ranker] ✅ Returning top {len(result)} products")
    return result
