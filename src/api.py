from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Knowledge Without Barriers - Bilingual Retrieval API", version="0.1.0")

_STATE: dict[str, Any] = {}


class PredictRequest(BaseModel):
    query: str = Field(..., min_length=1, description="English query text")
    top_k: int = Field(default=3, ge=1, le=10)
    abstention_threshold: float = Field(default=0.55, ge=0.0, le=1.0)


def _load_and_fit(train_path: Path = Path("data/iitb_train_cleaned.csv"), max_rows: int = 3000) -> dict[str, Any]:
    if not train_path.exists():
        raise FileNotFoundError(f"Dataset not found at {train_path}")

    df = pd.read_csv(train_path).dropna(subset=["en", "hi"]).head(max_rows).reset_index(drop=True)
    en_texts = df["en"].astype(str).tolist()
    hi_texts = df["hi"].astype(str).tolist()

    n_comp = min(64, max(8, len(df) - 2))
    en_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000)
    hi_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000)

    X_en = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(en_vec.fit_transform(en_texts))
    Y_hi = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(hi_vec.fit_transform(hi_texts))

    en_svd = TruncatedSVD(n_components=n_comp, random_state=42).fit(en_vec.transform(en_texts))
    hi_svd = TruncatedSVD(n_components=n_comp, random_state=42).fit(hi_vec.transform(hi_texts))

    ridge = Ridge(alpha=1.0).fit(X_en, Y_hi)
    candidate_hi_proj = hi_svd.transform(hi_vec.transform(hi_texts))

    return {
        "rows": len(df),
        "hi_texts": hi_texts,
        "en_texts": en_texts,
        "en_vec": en_vec,
        "en_svd": en_svd,
        "ridge": ridge,
        "candidate_hi_proj": candidate_hi_proj,
    }


@app.on_event("startup")
def startup_event() -> None:
    global _STATE
    _STATE = _load_and_fit()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "indexed_pairs": _STATE.get("rows", 0)}


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    if not _STATE:
        try:
            _STATE.update(_load_and_fit())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    q_vec = _STATE["en_vec"].transform([req.query])
    q_proj = _STATE["ridge"].predict(_STATE["en_svd"].transform(q_vec))
    sims = cosine_similarity(q_proj, _STATE["candidate_hi_proj"])[0]

    top_idx = np.argsort(sims)[::-1][: req.top_k]
    top_score = float(sims[top_idx[0]]) if len(top_idx) > 0 else 0.0
    abstain = top_score < req.abstention_threshold

    candidates = [
        {
            "rank": i + 1,
            "hi": _STATE["hi_texts"][int(idx)],
            "en_ref": _STATE["en_texts"][int(idx)],
            "similarity": round(float(sims[int(idx)]), 4),
        }
        for i, idx in enumerate(top_idx)
    ]

    return {
        "query": req.query,
        "abstain": abstain,
        "top_similarity": round(top_score, 4),
        "threshold": req.abstention_threshold,
        "candidates": candidates,
    }
