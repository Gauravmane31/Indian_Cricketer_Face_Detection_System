"""Architecture benchmark comparing SVM, Cosine-NN, and Prototype retrieval.

Supports TWO modes:
1. --mode synthetic-scale: Deterministic scalability/storage/latency benchmark at
   5, 50, 100, and 324 identities (explicitly tagged SYNTHETIC — NEVER real accuracy).
2. --mode live-facenet: Compares FaceNet+SVM, CosineNN, and PrototypeRetriever on the
   exact same leakage-safe splits (requires local FaceNet weights).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from src.config import CLASS_NAMES, RANDOM_SEED, REPORTS_DIR
from src.recognition_engine import CosineNNRetriever, PrototypeRetriever, l2_normalize


def run_synthetic_scale_benchmark(
    identity_counts: tuple[int, ...] = (5, 50, 100, 324),
    train_per_id: int = 12,
    embedding_dim: int = 512,
) -> dict:
    """Measure build time, incremental-add time, query latency, and storage size."""
    rng = np.random.default_rng(RANDOM_SEED)
    results = []
    for n_ids in identity_counts:
        # Synthetic unit-normalized cluster centers (NOT accuracy evaluation!)
        centers = l2_normalize(rng.normal(size=(n_ids, embedding_dim)))
        x_train = np.vstack([
            l2_normalize(centers[i] + rng.normal(scale=0.18, size=(train_per_id, embedding_dim)))
            for i in range(n_ids)
        ])
        y_train = np.repeat(np.arange(n_ids), train_per_id)
        pids = [f"player_{i:03d}" for i in y_train]
        queries = l2_normalize(rng.normal(size=(100, embedding_dim)))

        # Prototype retriever
        t0 = time.perf_counter()
        proto = PrototypeRetriever(embedding_dim=embedding_dim)
        proto.fit(x_train, pids)
        proto_fit_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        for q in queries:
            proto.query(q, top_k=3)
        proto_query_ms = ((time.perf_counter() - t0) * 1000) / len(queries)

        t0 = time.perf_counter()
        proto.add_or_update_identity("player_new", x_train[:train_per_id])
        proto_inc_ms = (time.perf_counter() - t0) * 1000

        with tempfile.TemporaryDirectory() as tmp:
            saved = proto.save(Path(tmp))
            proto_bytes = saved["centroids_bytes"] + saved["meta_bytes"]

        # Cosine NN retriever
        t0 = time.perf_counter()
        cos_nn = CosineNNRetriever(embedding_dim=embedding_dim)
        cos_nn.fit(x_train, pids)
        cos_fit_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for q in queries:
            cos_nn.query(q, top_k=3)
        cos_query_ms = ((time.perf_counter() - t0) * 1000) / len(queries)
        cos_raw_bytes = int(x_train.nbytes)

        # Linear SVM (with probability=True to match existing pipeline)
        t0 = time.perf_counter()
        svm = SVC(C=1.0, kernel="linear", probability=True, class_weight="balanced", random_state=RANDOM_SEED)
        svm.fit(x_train, y_train)
        svm_fit_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for q in queries[:20]:
            svm.predict_proba(q[np.newaxis, :])
        svm_query_ms = ((time.perf_counter() - t0) * 1000) / 20
        import joblib
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "svm.joblib"
            joblib.dump(svm, p)
            svm_bytes = p.stat().st_size

        results.append({
            "identities": n_ids,
            "train_embeddings": len(x_train),
            "prototype": {
                "fit_ms": round(proto_fit_ms, 2),
                "incremental_add_ms": round(proto_inc_ms, 3),
                "query_median_like_mean_ms": round(proto_query_ms, 4),
                "storage_bytes": proto_bytes,
            },
            "cosine_nn": {
                "fit_ms": round(cos_fit_ms, 2),
                "query_mean_ms": round(cos_query_ms, 4),
                "raw_embedding_bytes": cos_raw_bytes,
            },
            "linear_svm_platt": {
                "fit_ms": round(svm_fit_ms, 2),
                "query_mean_ms": round(svm_query_ms, 4),
                "storage_bytes": svm_bytes,
                "supports_incremental_add": False,
            },
        })

    payload = {
        "benchmark_type": "SYNTHETIC_SYSTEM_SCALABILITY_ONLY",
        "warning": "Measures retrieval compute, incremental update speed, and storage size ONLY — NOT real-world face recognition accuracy.",
        "embedding_dim": embedding_dim,
        "train_per_identity": train_per_id,
        "results": results,
    }
    out = REPORTS_DIR / "evaluation_extended" / "architecture_scale_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_live_facenet_comparison() -> dict:
    """Compare SVM, CosineNN, and PrototypeRetriever on identical real leakage-safe splits."""
    from src.dataset_loader import load_image_arrays
    from src.embedding_svm import extract_embeddings, load_svm_predictor
    from src.evaluate import _unknown_images

    x_train, y_train = load_image_arrays("train")
    x_val, y_val = load_image_arrays("validation")
    x_test, y_test = load_image_arrays("test")
    unk_cal = _unknown_images("calibration")
    unk_test = _unknown_images("test")

    e_train = extract_embeddings(x_train)
    e_val = extract_embeddings(x_val)
    e_test = extract_embeddings(x_test)
    e_unk_cal = extract_embeddings(unk_cal) if len(unk_cal) else np.empty((0, 512))
    e_unk_test = extract_embeddings(unk_test) if len(unk_test) else np.empty((0, 512))

    train_pids = [CLASS_NAMES[int(i)] for i in y_train]
    proto = PrototypeRetriever(512)
    proto.fit(e_train, train_pids)
    cos_nn = CosineNNRetriever(512)
    cos_nn.fit(e_train, train_pids)
    svm = load_svm_predictor()

    def _eval_retriever(retriever, name: str) -> dict:
        val_known = np.array([retriever.query(e, 1)[0][1] for e in e_val])
        val_unk = np.array([retriever.query(e, 1)[0][1] for e in e_unk_cal]) if len(e_unk_cal) else np.array([])
        cands = np.unique(np.concatenate([val_known, val_unk])) if len(val_unk) else np.array([float(np.quantile(val_known, 0.05))])
        best_thr, best_bal = 0.5, -1.0
        for thr in cands:
            bal = (np.mean(val_known >= thr) + (np.mean(val_unk < thr) if len(val_unk) else 1.0)) / 2
            if bal > best_bal:
                best_bal, best_thr = bal, float(thr)
        preds = [CLASS_NAMES.index(retriever.query(e, 1)[0][0]) for e in e_test]
        test_scores = np.array([retriever.query(e, 1)[0][1] for e in e_test])
        unk_scores = np.array([retriever.query(e, 1)[0][1] for e in e_unk_test]) if len(e_unk_test) else np.array([])
        return {
            "model": name,
            "val_threshold": best_thr,
            "test_top1_accuracy": float(accuracy_score(y_test, preds)),
            "test_macro_f1": float(f1_score(y_test, preds, average="macro", zero_division=0)),
            "known_acceptance_rate": float(np.mean(test_scores >= best_thr)),
            "unknown_rejection_rate": float(np.mean(unk_scores < best_thr)) if len(unk_scores) else None,
            "false_acceptance_rate": float(np.mean(unk_scores >= best_thr)) if len(unk_scores) else None,
        }

    svm_probs = svm.predict(x_test)
    svm_preds = np.argmax(svm_probs, axis=1)
    result = {
        "benchmark_type": "LIVE_FACENET_HELD_OUT_COMPARISON",
        "comparisons": [
            {
                "model": "facenet_svm_preserved",
                "test_top1_accuracy": float(accuracy_score(y_test, svm_preds)),
                "test_macro_f1": float(f1_score(y_test, svm_preds, average="macro", zero_division=0)),
            },
            _eval_retriever(proto, "facenet_prototype_cosine"),
            _eval_retriever(cos_nn, "facenet_cosine_nn"),
        ],
    }
    out = REPORTS_DIR / "evaluation_extended" / "live_architecture_comparison.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic-scale", "live-facenet"], default="synthetic-scale")
    args = parser.parse_args()
    if args.mode == "synthetic-scale":
        print(json.dumps(run_synthetic_scale_benchmark(), indent=2))
    else:
        print(json.dumps(run_live_facenet_comparison(), indent=2))


if __name__ == "__main__":
    main()
