from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity


def load_and_validate_pairs(csv_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required dataset file: {csv_path}")

    df = pd.read_csv(csv_path, nrows=max_rows)
    required_cols = {"en", "hi"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["en", "hi"]).copy()
    df["en"] = df["en"].astype(str).str.strip()
    df["hi"] = df["hi"].astype(str).str.strip()
    df = df[(df["en"].str.len() > 0) & (df["hi"].str.len() > 0)].reset_index(drop=True)

    if len(df) < 10:
        raise ValueError(f"{csv_path} has too few valid rows after filtering: {len(df)}")
    return df


def build_bilingual_alignment(
    train_df: pd.DataFrame,
    n_components: int,
    max_features: int,
    ridge_alpha: float,
) -> dict:
    en_vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
    )
    hi_vec = TfidfVectorizer(
        lowercase=False,
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=max_features,
        sublinear_tf=True,
    )

    X_en_tfidf = en_vec.fit_transform(train_df["en"])
    X_hi_tfidf = hi_vec.fit_transform(train_df["hi"])

    effective_en_dim = min(n_components, max(2, min(X_en_tfidf.shape) - 1))
    effective_hi_dim = min(n_components, max(2, min(X_hi_tfidf.shape) - 1))

    en_svd = TruncatedSVD(n_components=effective_en_dim, random_state=42)
    hi_svd = TruncatedSVD(n_components=effective_hi_dim, random_state=42)

    Z_en = en_svd.fit_transform(X_en_tfidf)
    Z_hi = hi_svd.fit_transform(X_hi_tfidf)

    # Map English latent representation to Hindi latent space
    aligner = Ridge(alpha=ridge_alpha)
    aligner.fit(Z_en, Z_hi)

    Z_hi_pred = aligner.predict(Z_en)
    # Normalize rows for cosine similarity search against candidate Hindi bank
    norms = np.linalg.norm(Z_hi, axis=1, keepdims=True) + 1e-12
    Z_hi_norm = Z_hi / norms

    return {
        "en_vec": en_vec,
        "hi_vec": hi_vec,
        "en_svd": en_svd,
        "hi_svd": hi_svd,
        "aligner": aligner,
        "Z_hi_norm": Z_hi_norm,
        "hi_texts": train_df["hi"].tolist(),
        "en_texts": train_df["en"].tolist(),
        "effective_en_dim": effective_en_dim,
        "effective_hi_dim": effective_hi_dim,
    }


def evaluate_retrieval(
    model_bundle: dict,
    val_df: pd.DataFrame,
    abstention_threshold: float,
    eval_limit: int = 500,
    sample_limit: int = 10,
) -> tuple[dict, list[dict]]:
    n_eval = min(len(val_df), eval_limit)
    sub_val = val_df.iloc[:n_eval].reset_index(drop=True)

    Z_en_val = model_bundle["en_svd"].transform(
        model_bundle["en_vec"].transform(sub_val["en"])
    )
    Z_hi_query = model_bundle["aligner"].predict(Z_en_val)
    Z_hi_query_norm = Z_hi_query / (np.linalg.norm(Z_hi_query, axis=1, keepdims=True) + 1e-12)

    # Cosine similarity against training Hindi candidate bank
    sim_matrix = cosine_similarity(Z_hi_query_norm, model_bundle["Z_hi_norm"])

    top1_correct = 0
    top5_correct = 0
    abstained = 0
    answered = 0
    top1_scores: list[float] = []
    samples: list[dict] = []

    train_hi_set = set(model_bundle["hi_texts"])
    for idx in range(n_eval):
        row_scores = sim_matrix[idx]
        top5_idx = np.argsort(-row_scores)[:5]
        best_idx = int(top5_idx[0])
        best_score = float(row_scores[best_idx])
        top1_scores.append(best_score)

        expected_hi = sub_val.loc[idx, "hi"]
        pred_hi = model_bundle["hi_texts"][best_idx]
        top5_hi = [model_bundle["hi_texts"][int(i)] for i in top5_idx]

        # Confidence/abstention gate: abstain when similarity falls below threshold
        is_abstained = best_score < abstention_threshold
        if is_abstained:
            abstained += 1
        else:
            answered += 1
            if pred_hi == expected_hi:
                top1_correct += 1
            if expected_hi in top5_hi:
                top5_correct += 1

        # Exact match is rare on unseen validation pairs; also track fuzzy token overlap for diagnostics
        if len(samples) < sample_limit:
            samples.append(
                {
                    "en_query": sub_val.loc[idx, "en"],
                    "expected_hi": expected_hi,
                    "predicted_hi": pred_hi,
                    "top1_cosine_sim": round(best_score, 4),
                    "abstained": is_abstained,
                    "exact_hi_in_train_bank": expected_hi in train_hi_set,
                }
            )

    metrics = {
        "val_evaluated_rows": float(n_eval),
        "abstention_rate": round(abstained / max(1, n_eval), 4),
        "answered_rate": round(answered / max(1, n_eval), 4),
        "val_top1_exact_acc": round(top1_correct / max(1, answered), 4),
        "val_top5_exact_acc": round(top5_correct / max(1, answered), 4),
        "mean_top1_cosine_sim": round(float(np.mean(top1_scores)), 4),
        "mean_entropy_proxy": round(
            float(np.mean([-math.log(max(1e-6, min(1.0, (s + 1.0) / 2.0))) for s in top1_scores])),
            4,
        ),
    }
    return metrics, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate KWB bilingual alignment baseline.")
    parser.add_argument("--train-path", type=Path, default=Path("data/iitb_train_cleaned.csv"))
    parser.add_argument("--val-path", type=Path, default=Path("data/iitb_validation_raw.csv"))
    parser.add_argument("--max-rows", type=int, default=20000)
    parser.add_argument("--n-components", type=int, default=64)
    parser.add_argument("--max-features", type=int, default=15000)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--abstention-threshold", type=float, default=0.35)
    parser.add_argument("--eval-limit", type=int, default=300)
    parser.add_argument("--experiment-name", type=str, default="KWB_Bilingual_Alignment")
    args = parser.parse_args()

    train_df = load_and_validate_pairs(args.train_path, max_rows=args.max_rows)
    val_df = load_and_validate_pairs(args.val_path, max_rows=args.eval_limit)

    print(f"Loaded train rows: {len(train_df)} | val rows: {len(val_df)}")

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=f"tfidf_svd_ridge_n{len(train_df)}"):
        bundle = build_bilingual_alignment(
            train_df=train_df,
            n_components=args.n_components,
            max_features=args.max_features,
            ridge_alpha=args.ridge_alpha,
        )
        metrics, samples = evaluate_retrieval(
            model_bundle=bundle,
            val_df=val_df,
            abstention_threshold=args.abstention_threshold,
            eval_limit=args.eval_limit,
        )

        mlflow.log_params(
            {
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "n_components": args.n_components,
                "effective_en_dim": bundle["effective_en_dim"],
                "effective_hi_dim": bundle["effective_hi_dim"],
                "max_features": args.max_features,
                "ridge_alpha": args.ridge_alpha,
                "abstention_threshold": args.abstention_threshold,
            }
        )
        mlflow.log_metrics(metrics)

        artifact_path = Path("data/bilingual_eval_samples.json")
        artifact_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(artifact_path))

        print("\n--- Bilingual Alignment Evaluation ---")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        print(f"Saved sample predictions artifact: {artifact_path}")


if __name__ == "__main__":
    main()
