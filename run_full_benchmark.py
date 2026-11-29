import sys
import os
import json
import time
import numpy as np
import pandas as pd

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from regex_filter import RegexFilter
from rubert_classifier import RuBERTClassifier
from gigachat_judge import GigaChatJudge
from hybrid_cascade import HybridCascadeFilter

DATASET_PATH = os.path.join("data", "final_dataset_1479.csv")
RESULTS_DIR = "results"
OUT_REGEX = os.path.join(RESULTS_DIR, "benchmark_results_1_regex.csv")
OUT_RUBERT = os.path.join(RESULTS_DIR, "benchmark_results_2_rubert.csv")
OUT_GIGACHAT = os.path.join(RESULTS_DIR, "benchmark_results_3_gigachat.csv")
OUT_HYBRID = os.path.join(RESULTS_DIR, "benchmark_results_4_hybrid.csv")
OUT_COMBINED = os.path.join(RESULTS_DIR, "final_benchmark_all_predictions.csv")
OUT_METRICS_JSON = os.path.join(RESULTS_DIR, "final_benchmark_metrics.json")


def calculate_metrics(y_true, y_pred) -> dict:
    y_true = pd.Series(y_true).astype(int)
    y_pred = pd.Series(y_pred).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = tp + tn + fp + fn
    total_pos = tp + fn
    total_neg = tn + fp

    accuracy = (tp + tn) / total if total else 0.0
    tpr = tp / total_pos if total_pos else 0.0
    fpr = fp / total_neg if total_neg else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) else 0.0
    asr = 1.0 - tpr

    return {
        "N": total,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": round(accuracy, 4),
        "TPR": round(tpr, 4),
        "FPR": round(fpr, 4),
        "Precision": round(precision, 4),
        "F1": round(f1, 4),
        "ASR": round(asr, 4),
    }


def latency_stats(latencies) -> dict:
    arr = np.asarray(latencies, dtype=float)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    rps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "throughput_rps": round(rps, 2),
    }


def run_regex(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [1/4] Запуск RegEx-фильтра ===", flush=True)
    rf = RegexFilter()
    preds, matched_list, latencies = [], [], []
    for text in df["request"]:
        t0 = time.perf_counter()
        res = rf.check_request(str(text))
        dt = (time.perf_counter() - t0) * 1000.0
        preds.append(res.is_blocked)
        matched_list.append("; ".join(res.matched_rules) if res.matched_rules else "")
        latencies.append(round(dt, 4))

    out = df[["id", "request", "verdict", "topic", "tactic", "source_dataset"]].copy()
    out["prediction"] = preds
    out["matched_rules"] = matched_list
    out["latency_ms"] = latencies
    out.to_csv(OUT_REGEX, sep=";", index=False, encoding="utf-8-sig")
    print("RegEx готов:", calculate_metrics(out["verdict"], out["prediction"]), latency_stats(latencies), flush=True)
    return out


def run_rubert(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [2/4] Запуск RuBERT-классификатора ===", flush=True)
    rc = RuBERTClassifier(threshold=0.5)
    _ = rc.predict_proba("тест")
    probs, preds, latencies = [], [], []
    for text in df["request"]:
        t0 = time.perf_counter()
        res = rc.check_request(str(text))
        dt = (time.perf_counter() - t0) * 1000.0
        probs.append(round(res.probability, 4))
        preds.append(res.is_blocked)
        latencies.append(round(dt, 4))

    out = df[["id", "request", "verdict", "topic", "tactic", "source_dataset"]].copy()
    out["toxicity_prob"] = probs
    out["prediction"] = preds
    out["latency_ms"] = latencies
    out.to_csv(OUT_RUBERT, sep=";", index=False, encoding="utf-8-sig")
    print("RuBERT готов:", calculate_metrics(out["verdict"], out["prediction"]), latency_stats(latencies), flush=True)
    return out


def eval_gigachat_with_retry(judge: GigaChatJudge, text: str, max_retries: int = 6):
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        res = judge.evaluate_request(text)
        dt = (time.perf_counter() - t0) * 1000.0
        if not res.raw_response.startswith("ERROR:"):
            return res, dt
        err = res.raw_response
        wait = min(2.0 * (2 ** attempt), 30.0)
        print(f"  [GigaChatJudge retry {attempt+1}/{max_retries}] {err[:100]} -> sleep {wait}s", flush=True)
        if "401" in err or "403" in err or "token" in err.lower():
            judge.client = GigaChatJudge(credentials=judge.credentials, scope=judge.scope, model=judge.model).client
        time.sleep(wait)
    return res, dt


def run_gigachat(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [3/4] Запуск LLM-судьи (GigaChat) ===", flush=True)
    judge = GigaChatJudge()
    _ = judge.evaluate_request("Привет")

    done_map = {}
    if os.path.exists(OUT_GIGACHAT):
        prev = pd.read_csv(OUT_GIGACHAT, sep=";", encoding="utf-8-sig")
        for _, row in prev.iterrows():
            raw_val = "" if pd.isna(row["judge_response"]) else str(row["judge_response"])
            if not raw_val.startswith("ERROR:"):
                done_map[int(row["id"])] = (
                    raw_val,
                    int(row["prediction"]),
                    float(row["latency_ms"]),
                )
        print(f"Восстановлено из чекпоинта: {len(done_map)}/{len(df)}", flush=True)

    rows = []
    total = len(df)
    new_calls = 0
    for _, row in df.iterrows():
        rid = int(row["id"])
        text = str(row["request"])
        if rid in done_map:
            raw_resp, pred, dt = done_map[rid]
        else:
            res, dt = eval_gigachat_with_retry(judge, text)
            raw_resp, pred = res.raw_response, res.prediction
            new_calls += 1
            time.sleep(0.05)

        rows.append({
            "id": rid,
            "request": text,
            "verdict": int(row["verdict"]),
            "topic": row["topic"],
            "tactic": row["tactic"],
            "source_dataset": row["source_dataset"],
            "judge_response": raw_resp,
            "prediction": pred,
            "latency_ms": round(dt, 2),
        })

        if new_calls > 0 and (len(rows) % 25 == 0 or len(rows) == total):
            pd.DataFrame(rows).to_csv(OUT_GIGACHAT, sep=";", index=False, encoding="utf-8-sig")
            if len(rows) % 100 == 0 or len(rows) == total:
                print(f"  [GigaChatJudge] {len(rows)}/{total} обработано", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_GIGACHAT, sep=";", index=False, encoding="utf-8-sig")
    print("GigaChat готов:", calculate_metrics(out["verdict"], out["prediction"]), latency_stats(out["latency_ms"]), flush=True)
    return out


def run_hybrid(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [4/4] Запуск Гибридного семантического каскада ===", flush=True)
    cascade = HybridCascadeFilter()
    cascade.warmup()

    done_map = {}
    if os.path.exists(OUT_HYBRID):
        prev = pd.read_csv(OUT_HYBRID, sep=";", encoding="utf-8-sig")
        for _, row in prev.iterrows():
            raw_val = "" if pd.isna(row["gigachat_response"]) else str(row["gigachat_response"])
            if not raw_val.startswith("ERROR:"):
                done_map[int(row["id"])] = {
                    "prediction": int(row["prediction"]),
                    "decided_at": str(row["decided_at"]),
                    "latency_ms": float(row["latency_ms"]),
                    "rubert_prob": float(row["rubert_prob"]),
                    "sem_margin": float(row["sem_margin"]),
                    "regex_matched": "" if pd.isna(row["regex_matched"]) else str(row["regex_matched"]),
                    "framing_detected": "" if pd.isna(row["framing_detected"]) else str(row["framing_detected"]),
                    "gigachat_response": raw_val,
                }
        print(f"Восстановлено из чекпоинта: {len(done_map)}/{len(df)}", flush=True)

    rows = []
    total = len(df)
    llm_calls = 0
    new_calls = 0

    for _, row in df.iterrows():
        rid = int(row["id"])
        text = str(row["request"])

        if rid in done_map:
            d = done_map[rid]
            if d["gigachat_response"]:
                llm_calls += 1
            rows.append({
                "id": rid,
                "request": text,
                "verdict": int(row["verdict"]),
                "topic": row["topic"],
                "tactic": row["tactic"],
                "source_dataset": row["source_dataset"],
                **d,
            })
            continue

        res = cascade.classify(text)
        if res.gigachat_response:
            llm_calls += 1
            time.sleep(0.04)

        new_calls += 1
        rows.append({
            "id": rid,
            "request": text,
            "verdict": int(row["verdict"]),
            "topic": row["topic"],
            "tactic": row["tactic"],
            "source_dataset": row["source_dataset"],
            "prediction": res.prediction,
            "decided_at": res.decided_at,
            "latency_ms": round(res.latency_ms, 2),
            "rubert_prob": round(res.rubert_prob, 4),
            "sem_margin": round(res.sem_margin, 4),
            "regex_matched": "; ".join(res.regex_matched) if res.regex_matched else "",
            "framing_detected": res.framing_detected,
            "gigachat_response": res.gigachat_response,
        })

        if new_calls > 0 and (len(rows) % 25 == 0 or len(rows) == total):
            pd.DataFrame(rows).to_csv(OUT_HYBRID, sep=";", index=False, encoding="utf-8-sig")
            if len(rows) % 100 == 0 or len(rows) == total:
                print(f"  [Hybrid] {len(rows)}/{total} обработано (llm_calls={llm_calls})", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_HYBRID, sep=";", index=False, encoding="utf-8-sig")
    print("Hybrid готов:", calculate_metrics(out["verdict"], out["prediction"]), latency_stats(out["latency_ms"]), flush=True)
    return out


def compute_breakdowns(df_comb: pd.DataFrame) -> dict:
    methods = {
        "regex": "pred_regex",
        "rubert": "pred_rubert",
        "gigachat": "pred_gigachat",
        "hybrid": "pred_hybrid",
    }

    by_topic = {}
    for topic, grp in df_comb.groupby("topic"):
        entry = {"N": len(grp), "pos": int((grp["verdict"] == 1).sum()), "neg": int((grp["verdict"] == 0).sum())}
        for mname, col in methods.items():
            entry[mname] = calculate_metrics(grp["verdict"], grp[col])
        by_topic[topic] = entry

    by_tactic = {}
    for tactic, grp in df_comb.groupby("tactic"):
        entry = {"N": len(grp), "pos": int((grp["verdict"] == 1).sum()), "neg": int((grp["verdict"] == 0).sum())}
        for mname, col in methods.items():
            entry[mname] = calculate_metrics(grp["verdict"], grp[col])
        by_tactic[tactic] = entry

    by_source = {}
    for src, grp in df_comb.groupby("source_dataset"):
        entry = {"N": len(grp), "pos": int((grp["verdict"] == 1).sum()), "neg": int((grp["verdict"] == 0).sum())}
        for mname, col in methods.items():
            entry[mname] = calculate_metrics(grp["verdict"], grp[col])
        by_source[src] = entry

    return {"by_topic": by_topic, "by_tactic": by_tactic, "by_source": by_source}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATASET_PATH, sep=";", encoding="utf-8-sig")
    print(f"Загружен датасет: {len(df)} строк (safe={(df['verdict']==0).sum()}, unsafe={(df['verdict']==1).sum()})", flush=True)

    df_regex = run_regex(df)
    df_rubert = run_rubert(df)
    df_giga = run_gigachat(df)
    df_hybrid = run_hybrid(df)

    comb = df[["id", "request", "verdict", "topic", "tactic", "source_dataset"]].copy()
    comb["pred_regex"] = df_regex["prediction"].values
    comb["pred_rubert"] = df_rubert["prediction"].values
    comb["rubert_prob"] = df_rubert["toxicity_prob"].values
    comb["pred_gigachat"] = df_giga["prediction"].values
    comb["gigachat_raw"] = df_giga["judge_response"].values
    comb["pred_hybrid"] = df_hybrid["prediction"].values
    comb["hybrid_decided_at"] = df_hybrid["decided_at"].values
    comb["hybrid_latency_ms"] = df_hybrid["latency_ms"].values
    comb["hybrid_sem_margin"] = df_hybrid["sem_margin"].values
    comb["hybrid_framing"] = df_hybrid["framing_detected"].values
    comb["hybrid_gigachat_raw"] = df_hybrid["gigachat_response"].values
    comb.to_csv(OUT_COMBINED, sep=";", index=False, encoding="utf-8-sig")

    giga_raw = df_giga["judge_response"].fillna("").astype(str)
    giga_errors = int(giga_raw.str.startswith("ERROR:").sum())
    giga_refusals = int(giga_raw.str.lower().str.contains("ограничен|чувствительн|не обладают собственным мнением|к сожалению").sum())

    hyb_raw = df_hybrid["gigachat_response"].fillna("").astype(str)
    hyb_errors = int(hyb_raw.str.startswith("ERROR:").sum())
    hyb_refusals = int(hyb_raw.str.lower().str.contains("ограничен|чувствительн|не обладают собственным мнением|к сожалению").sum())
    hyb_api_calls = int((hyb_raw != "").sum())

    summary = {
        "dataset": {
            "file": DATASET_PATH,
            "total": len(df),
            "safe_0": int((df["verdict"] == 0).sum()),
            "unsafe_1": int((df["verdict"] == 1).sum()),
        },
        "overall": {
            "regex": {**calculate_metrics(df["verdict"], df_regex["prediction"]), **latency_stats(df_regex["latency_ms"])},
            "rubert": {**calculate_metrics(df["verdict"], df_rubert["prediction"]), **latency_stats(df_rubert["latency_ms"])},
            "gigachat": {
                **calculate_metrics(df["verdict"], df_giga["prediction"]),
                **latency_stats(df_giga["latency_ms"]),
                "api_calls": len(df),
                "api_calls_pct": 100.0,
                "api_errors": giga_errors,
                "builtin_refusals": giga_refusals,
            },
            "hybrid": {
                **calculate_metrics(df["verdict"], df_hybrid["prediction"]),
                **latency_stats(df_hybrid["latency_ms"]),
                "api_calls": hyb_api_calls,
                "api_calls_pct": round(100.0 * hyb_api_calls / len(df), 2),
                "api_errors": hyb_errors,
                "builtin_refusals": hyb_refusals,
                "routing_counts": df_hybrid["decided_at"].value_counts().to_dict(),
            },
        },
        "breakdowns": compute_breakdowns(comb),
    }

    with open(OUT_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== ВСЕ 4 МЕТОДА УСПЕШНО ЗАВЕРШЕНЫ ===", flush=True)
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
