import argparse, json, hashlib, random
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from src.evaluation.bilstm_inference import load_bilstm, predict_texts

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]
TEXT = ["text_clean", "Text", "text", "reviewText", "review_text"]
NEIGH = {
    "a": "sqwz",
    "b": "vghn",
    "c": "xdfv",
    "d": "serfcx",
    "e": "wsdr",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "i": "ujko",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "awedxz",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}


def rng(seed, i, rate):
    return random.Random(
        int(hashlib.sha256(f"{seed}:{i}:{rate}".encode()).hexdigest()[:16], 16)
    )


def typo(s, r):
    ch = list(str(s))
    candidates = []
    i = 0
    while i < len(ch):
        if ch[i].isalpha():
            j = i
            while j < len(ch) and ch[j].isalpha():
                j += 1
            if j - i >= 5:
                candidates.extend(range(i + 2, j))
            i = j
        else:
            i += 1
    if not candidates:
        return str(s), False
    k = r.choice(candidates)
    old = ch[k]
    op = r.choice(["replace", "delete", "swap"])
    if op == "delete":
        del ch[k]
    elif op == "swap" and k + 1 < len(ch) and ch[k + 1].isalpha():
        ch[k], ch[k + 1] = ch[k + 1], ch[k]
    else:
        low = old.lower()
        if low not in NEIGH:
            return str(s), False
        x = r.choice(NEIGH[low])
        ch[k] = x.upper() if old.isupper() else x
    return "".join(ch), True


def score(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(
            f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)
        ),
        "negative_f1": float(f1_score(y, p, pos_label=0, zero_division=0)),
        "positive_f1": float(f1_score(y, p, pos_label=1, zero_division=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=PROTOCOLS + ["all"], default="all")
    ap.add_argument("--data-dir", default="data/splits")
    ap.add_argument("--model-dir", default="results/bilstm")
    ap.add_argument("--output-dir", default="results/robustness/bilstm/typo")
    ap.add_argument("--text-col")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--rates", default="0.10,0.20,0.40")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rates = [float(x) for x in a.rates.split(",")]
    protos = PROTOCOLS if a.protocol == "all" else [a.protocol]
    summaries = []
    for proto in protos:
        df = pd.read_parquet(Path(a.data_dir) / proto / "test.parquet")
        col = a.text_col or next((x for x in TEXT if x in df), None)
        if not col or "label" not in df:
            raise ValueError(f"Missing text/label: {list(df.columns)}")
        df = (
            df[df[col].fillna("").astype(str).str.strip().ne("")]
            .copy()
            .reset_index(drop=True)
        )
        texts = df[col].fillna("").astype(str).tolist()
        y = pd.to_numeric(df.label).astype(int).to_numpy()
        m, v, c, d = load_bilstm(Path(a.model_dir) / proto, a.device)
        clean, cp = predict_texts(texts, m, v, c["max_length"], d, a.batch_size)
        cm = score(y, clean)
        result = {
            "model": "BiLSTM",
            "protocol": proto,
            "seed": a.seed,
            "perturbation": "At most one local character typo per selected review; word length >=5; edit after first two characters.",
            "n_examples": len(df),
            "clean": cm,
            "rates": {},
        }
        od = Path(a.output_dir) / proto
        od.mkdir(parents=True, exist_ok=True)
        for rate in rates:
            changed = []
            flags = []
            selected = []
            for i, s in enumerate(texts):
                rr = rng(a.seed, i, rate)
                sel = rr.random() < rate
                selected.append(sel)
                z, done = typo(s, rr) if sel else (s, False)
                changed.append(z)
                flags.append(done)
            p, pp = predict_texts(changed, m, v, c["max_length"], d, a.batch_size)
            same = p == clean
            sc = score(y, p)
            result["rates"][f"{rate:.2f}"] = {
                **sc,
                "selected_fraction": float(np.mean(selected)),
                "actual_fraction_of_reviews_modified": float(np.mean(flags)),
                "prediction_consistency_all": float(np.mean(same)),
                "prediction_consistency_on_clean_correct_examples": (
                    float(np.mean(same[clean == y])) if np.any(clean == y) else None
                ),
                "clean_to_perturbed_macro_f1_delta": sc["macro_f1"] - cm["macro_f1"],
            }
            out = df.copy()
            out["clean_prediction"] = clean
            out["perturbed_text"] = changed
            out["perturbed_prediction"] = p
            out["clean_probability_positive"] = cp
            out["perturbed_probability_positive"] = pp
            out["was_selected"] = selected
            out["was_modified"] = flags
            out.to_csv(od / f"bilstm_typo_predictions_{rate:.2f}.csv", index=False)
        (od / "bilstm_typo_metrics.json").write_text(json.dumps(result, indent=2))
        summaries.append(
            {
                "protocol": proto,
                "clean_macro_f1": cm["macro_f1"],
                **{f"macro_f1_{k}": v["macro_f1"] for k, v in result["rates"].items()},
                **{
                    f"consistency_{k}": v["prediction_consistency_all"]
                    for k, v in result["rates"].items()
                },
            }
        )
        print(json.dumps(result, indent=2))
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(
        Path(a.output_dir) / "bilstm_typo_protocol_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()
