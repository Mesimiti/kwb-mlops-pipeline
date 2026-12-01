from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd


def load_or_seed_dataset(csv_path: str = "data/kwb_bilingual_sample.csv") -> pd.DataFrame:
    # Step 1.1: Load local dataset CSV or create 120 sample rows (>=100 samples)
    p = Path(csv_path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "text_len": 10 + (i % 24),
                "hindi_chars": (i * 5) % 36,
                "sim_score": round(0.20 + 0.65 * ((i % 10) / 9), 3),
                "domain": "ncert_hi" if i % 2 == 0 else "iitb_foreign_hi",
                "is_grounded": int(i % 2 == 0),
            }
            for i in range(120)
        ]
        pd.DataFrame(rows).to_csv(p, index=False)
    return pd.read_csv(p)


def check_prereq_dag() -> int:
    # Step 1.2: Verify prerequisite links form an acyclic directed graph (DAG)
    g = nx.DiGraph()
    g.add_edges_from([
        ("CHARGE", "POTENTIAL"),
        ("CHARGE", "OHM_LAW"),
        ("POTENTIAL", "OHM_LAW"),
        ("OHM_LAW", "SERIES_PARALLEL"),
    ])
    assert nx.is_directed_acyclic_graph(g), "Cycle detected in prerequisite DAG"
    return g.number_of_edges()


def layer_shapes_and_macs(seq_len: int = 16, d_model: int = 384, h: int = 32, w: int = 32) -> dict:
    # Step 1.3: Compute Transformer/linear MACs and Conv2D output shape & MACs
    lin_macs = seq_len * d_model * d_model
    h_out, w_out = (h + 2 - 3) + 1, (w + 2 - 3) + 1
    conv_macs = h_out * w_out * 16 * (3 * 3 * 3)
    return {
        "lin_shape": (1, seq_len, d_model),
        "fwd_macs": lin_macs,
        "bwd_macs_est": 2 * lin_macs,
        "conv_shape": (1, 16, h_out, w_out),
        "conv_macs": conv_macs,
    }

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def softmax_entropy_guard(sims: np.ndarray, tau: float = 0.2, sim_min: float = 0.35, ent_max: float = 0.88) -> dict:
    # Step 2.1: Compute temperature-scaled softmax, normalized Shannon entropy, and abstention flag
    z = (sims - np.max(sims)) / max(tau, 1e-4)
    probs = np.exp(z) / np.sum(np.exp(z))
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(max(len(probs), 2)))
    abstain = bool((np.max(sims) < sim_min) or (entropy > ent_max))
    return {"probs": probs, "entropy": round(entropy, 4), "abstain": abstain}


def run_mlflow_baseline(df: pd.DataFrame) -> dict:
    # Step 2.2: Train baseline classifiers and log accuracy + input_example to SQLite MLflow
    X = df[["text_len", "hindi_chars", "sim_score"]]
    y = df["is_grounded"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("kwb_nlp_mlops")

    scores = {}
    candidates = {
        "logreg_baseline": LogisticRegression(max_iter=500),
        "rf_baseline": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for name, clf in candidates.items():
        with mlflow.start_run(run_name=name):
            clf.fit(X_tr, y_tr)
            acc = float(accuracy_score(y_te, clf.predict(X_te)))
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(clf, name=name, input_example=X_te.iloc[:2])
            scores[name] = round(acc, 4)
    return scores


if __name__ == "__main__":
    # Step 3.1: Run end-to-end verification and print summary metrics
    df = load_or_seed_dataset()
    edges = check_prereq_dag()
    math_stats = layer_shapes_and_macs()
    guard_out = softmax_entropy_guard(np.array([0.65, 0.42, 0.15]))
    ml_scores = run_mlflow_baseline(df)
    print(f"Rows: {len(df)} | DAG Edges: {edges} | Abstain: {guard_out['abstain']} | Entropy: {guard_out['entropy']}")
    print(f"MLflow: {ml_scores} | Layer Math: {math_stats}")