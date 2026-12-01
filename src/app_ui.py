from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from train_bilingual import build_bilingual_alignment, load_and_validate_pairs


PRESET_QUERIES = [
    "Newton's laws of motion and inertia",
    "Electric circuits, voltage, current, and resistance",
    "Photosynthesis and energy conversion in plants",
    "Give your application an accessibility workout",
]


def resolve_dataset_path(preferred_path: Path) -> Path:
    if preferred_path.exists():
        return preferred_path
    fallback = Path("data/kwb_bilingual_sample.csv")
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Neither {preferred_path} nor fallback {fallback} was found."
    )


def create_query_fn(model_bundle: dict, dataset_label: str):
    def query_bilingual(
        en_query: str,
        abstention_threshold: float,
        top_k: int,
    ) -> tuple[str, str, str, pd.DataFrame, str]:
        text = (en_query or "").strip()
        threshold = float(abstention_threshold)
        k = max(1, min(int(top_k), len(model_bundle["hi_texts"])))

        empty_df = pd.DataFrame(columns=["Rank", "Cosine Similarity", "Hindi Candidate"])

        if not text:
            return (
                "ABSTAINED (Empty Query)",
                "0.0000",
                f"{-threshold:+.4f}",
                empty_df,
                "No input text provided. Enter an English concept or sentence to evaluate retrieval confidence.",
            )

        Z_en_q = model_bundle["en_svd"].transform(model_bundle["en_vec"].transform([text]))
        Z_hi_q = model_bundle["aligner"].predict(Z_en_q)
        Z_hi_q_norm = Z_hi_q / (np.linalg.norm(Z_hi_q, axis=1, keepdims=True) + 1e-12)

        scores = cosine_similarity(Z_hi_q_norm, model_bundle["Z_hi_norm"])[0]
        top_idx = np.argsort(-scores)[:k]

        best_idx = int(top_idx[0])
        second_idx = int(top_idx[1]) if len(top_idx) > 1 else best_idx
        best_score = float(scores[best_idx])
        second_score = float(scores[second_idx])
        margin = best_score - second_score
        gap_vs_threshold = best_score - threshold
        is_abstained = best_score < threshold

        status = (
            f"ABSTAINED  |  sim {best_score:.4f} < threshold {threshold:.2f}"
            if is_abstained
            else f"ANSWERED  |  sim {best_score:.4f} >= threshold {threshold:.2f}"
        )

        rows = []
        for rank, idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "Rank": rank,
                    "Cosine Similarity": round(float(scores[int(idx)]), 4),
                    "Hindi Candidate": model_bundle["hi_texts"][int(idx)],
                }
            )
        candidates_df = pd.DataFrame(rows)

        if is_abstained:
            explanation = (
                f"Decision: ABSTAINED because top-1 cosine similarity ({best_score:.4f}) is below "
                f"the abstention threshold ({threshold:.2f}, gap = {gap_vs_threshold:+.4f}).\n"
                f"Top-1 to Top-2 score margin: {margin:.4f}  |  Index source: {dataset_label}\n"
                "Safe fallback triggered: withholding unverified Hindi match to prevent misleading output."
            )
        else:
            top_hi = model_bundle["hi_texts"][best_idx]
            explanation = (
                f"Decision: ANSWERED because top-1 cosine similarity ({best_score:.4f}) meets or exceeds "
                f"the abstention threshold ({threshold:.2f}, gap = {gap_vs_threshold:+.4f}).\n"
                f"Top-1 to Top-2 score margin: {margin:.4f}  |  Index source: {dataset_label}\n"
                f"Selected Hindi Match: {top_hi}"
            )

        return (
            status,
            f"{best_score:.4f}",
            f"{gap_vs_threshold:+.4f}",
            candidates_df,
            explanation,
        )

    return query_bilingual


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upgraded Gradio UI for Knowledge Without Barriers bilingual retrieval & abstention."
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/iitb_train_cleaned.csv"))
    parser.add_argument("--max-rows", type=int, default=30000)
    parser.add_argument("--n-components", type=int, default=64)
    parser.add_argument("--max-features", type=int, default=15000)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--default-threshold", type=float, default=0.82)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    resolved_path = resolve_dataset_path(args.train_path)
    train_df = load_and_validate_pairs(resolved_path, max_rows=args.max_rows)
    bundle = build_bilingual_alignment(
        train_df=train_df,
        n_components=args.n_components,
        max_features=args.max_features,
        ridge_alpha=args.ridge_alpha,
    )
    dataset_label = f"{resolved_path.name} (n={len(train_df)}, dim={bundle['effective_hi_dim']})"
    query_fn = create_query_fn(bundle, dataset_label=dataset_label)

    with gr.Blocks(title="Knowledge Without Barriers — Bilingual NLP Studio") as demo:
        gr.Markdown(
            "# Knowledge Without Barriers — Bilingual Retrieval & Abstention Studio\n"
            "Explainable English–Hindi semantic alignment (`TF-IDF + TruncatedSVD + Ridge`) with "
            "confidence-gated abstention for accessible learning workflows."
        )
        gr.Markdown(f"**Active Corpus Index:** `{dataset_label}`")

        with gr.Row():
            en_input = gr.Textbox(
                label="English Query / Concept Prompt",
                placeholder="Type an English concept or pick a preset below...",
                lines=2,
                scale=4,
            )
            run_btn = gr.Button("Evaluate Query", variant="primary", scale=1)

        gr.Examples(
            examples=[[q] for q in PRESET_QUERIES],
            inputs=[en_input],
            label="Quick Test Prompts (Curriculum & Corpus Samples)",
        )

        with gr.Row():
            threshold_slider = gr.Slider(
                minimum=0.10,
                maximum=0.99,
                value=args.default_threshold,
                step=0.01,
                label="Abstention Threshold (Cosine Similarity)",
            )
            topk_slider = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Top-K Candidates",
            )

        with gr.Row():
            status_box = gr.Textbox(label="Decision Status", interactive=False, scale=2)
            score_box = gr.Textbox(label="Top-1 Cosine Similarity", interactive=False, scale=1)
            gap_box = gr.Textbox(label="Score vs. Threshold Gap", interactive=False, scale=1)

        explanation_box = gr.Textbox(
            label="Explainability & Abstention Rationale",
            lines=4,
            interactive=False,
        )

        candidates_table = gr.Dataframe(
            headers=["Rank", "Cosine Similarity", "Hindi Candidate"],
            datatype=["number", "number", "str"],
            label="Top-K Bilingual Candidate Matches",
            interactive=False,
            wrap=True,
        )

        run_btn.click(
            fn=query_fn,
            inputs=[en_input, threshold_slider, topk_slider],
            outputs=[status_box, score_box, gap_box, candidates_table, explanation_box],
        )

    demo.launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
