from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def build_monitoring_frame(df: pd.DataFrame, threshold: float = 0.55) -> pd.DataFrame:
    en_words = df["en"].astype(str).str.split().str.len()
    hi_words = df["hi"].astype(str).str.split().str.len()
    en_chars = df["en"].astype(str).str.len()
    hi_chars = df["hi"].astype(str).str.len()
    ratio = (en_words + 1.0) / (hi_words + 1.0)
    sim_proxy = (1.0 / (1.0 + (ratio - 1.0).abs())).clip(0.0, 1.0)
    abstain_flag = (sim_proxy < threshold).astype(int)

    return pd.DataFrame(
        {
            "en_words": en_words,
            "hi_words": hi_words,
            "en_chars": en_chars,
            "hi_chars": hi_chars,
            "sim_proxy": sim_proxy.round(4),
            "abstain_flag": abstain_flag,
        }
    )


def run_monitoring(
    ref_path: Path = Path("data/iitb_train_cleaned.csv"),
    curr_path: Path = Path("data/iitb_validation_raw.csv"),
    out_dir: Path = Path("reports"),
    sample_size: int = 500,
) -> dict:
    ref_df = build_monitoring_frame(
        pd.read_csv(ref_path).dropna(subset=["en", "hi"]).head(sample_size)
    )
    curr_df = build_monitoring_frame(
        pd.read_csv(curr_path).dropna(subset=["en", "hi"]).head(sample_size)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "drift_report.html"
    json_path = out_dir / "drift_summary.json"

    evidently_used = False
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=curr_df)
        report.save_html(str(html_path))
        evidently_used = True
    except Exception:
        pass

    summary = {
        "evidently_html_generated": evidently_used,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(curr_df)),
        "ref_mean_en_words": round(float(ref_df["en_words"].mean()), 2),
        "curr_mean_en_words": round(float(curr_df["en_words"].mean()), 2),
        "ref_abstention_rate": round(float(ref_df["abstain_flag"].mean()), 4),
        "curr_abstention_rate": round(float(curr_df["abstain_flag"].mean()), 4),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_monitoring(), indent=2))
