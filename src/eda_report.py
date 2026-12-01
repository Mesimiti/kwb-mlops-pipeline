from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def summarize_split(df: pd.DataFrame, name: str) -> dict:
    en_words = df["en"].astype(str).str.split().str.len()
    hi_words = df["hi"].astype(str).str.split().str.len()
    en_chars = df["en"].astype(str).str.len()
    hi_chars = df["hi"].astype(str).str.len()

    return {
        "split": name,
        "row_count": int(len(df)),
        "meets_100_sample_floor": bool(len(df) >= 100),
        "duplicate_pairs": int(df.duplicated(subset=["en", "hi"]).sum()),
        "en_words_mean": round(float(en_words.mean()), 2),
        "en_words_median": float(en_words.median()),
        "hi_words_mean": round(float(hi_words.mean()), 2),
        "hi_words_median": float(hi_words.median()),
        "en_chars_mean": round(float(en_chars.mean()), 2),
        "hi_chars_mean": round(float(hi_chars.mean()), 2),
    }


def run_eda(
    train_path: Path = Path("data/iitb_train_cleaned.csv"),
    val_path: Path = Path("data/iitb_validation_raw.csv"),
    out_dir: Path = Path("reports"),
) -> dict:
    train_df = pd.read_csv(train_path).dropna(subset=["en", "hi"])
    val_df = pd.read_csv(val_path).dropna(subset=["en", "hi"])

    summary = {
        "train": summarize_split(train_df, "train"),
        "validation": summarize_split(val_df, "validation"),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eda_summary.json"
    md_path = out_dir / "eda_summary.md"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Bilingual Dataset EDA Summary",
        "",
        "| Split | Rows | >=100 Samples | Dup Pairs | EN Words (Mean/Med) | HI Words (Mean/Med) |",
        "|---|---:|:---:|---:|---:|---:|",
    ]
    for key in ("train", "validation"):
        s = summary[key]
        lines.append(
            f"| {s['split']} | {s['row_count']} | {s['meets_100_sample_floor']} | "
            f"{s['duplicate_pairs']} | {s['en_words_mean']} / {s['en_words_median']} | "
            f"{s['hi_words_mean']} / {s['hi_words_median']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
