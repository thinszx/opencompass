import json
import math
import os
import re
import unicodedata
from collections import Counter

import pandas as pd
from datasets import Dataset, DatasetDict

from opencompass.openicl import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import get_data_path

from .base import BaseDataset


# ---------------------------------------------------------------------------
# Text normalization (from official scorer task/metric.py)
# ---------------------------------------------------------------------------
def _normalize_text(s):
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s))
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.strip()
    if len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0]:
        s = s[1:-1].strip()
    s = s.lower()
    s = " ".join(s.split())
    s = s.rstrip(".")
    s = s.strip()
    return s


# ---------------------------------------------------------------------------
# chrF (character n-gram F-score), self-contained
# ---------------------------------------------------------------------------
def _char_ngrams(s, n):
    s = s.replace(" ", "")
    if len(s) < n:
        return Counter()
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def _chrf_score(hyp, ref, max_n=6, beta=2.0):
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    p_orders, r_orders = [], []
    for n in range(1, max_n + 1):
        h = _char_ngrams(hyp, n)
        r = _char_ngrams(ref, n)
        h_total = sum(h.values())
        r_total = sum(r.values())
        matches = sum((h & r).values())
        if h_total > 0:
            p_orders.append(matches / h_total)
        if r_total > 0:
            r_orders.append(matches / r_total)
    if not p_orders or not r_orders:
        return 0.0
    chr_p = sum(p_orders) / len(p_orders)
    chr_r = sum(r_orders) / len(r_orders)
    if chr_p == 0 and chr_r == 0:
        return 0.0
    b2 = beta * beta
    denom = b2 * chr_p + chr_r
    if denom == 0:
        return 0.0
    return (1 + b2) * chr_p * chr_r / denom


# ---------------------------------------------------------------------------
# Per-item scoring
# ---------------------------------------------------------------------------
def _item_scores(pred, gold_alts):
    p = _normalize_text(pred)
    best_em, best_cf = 0.0, 0.0
    for gold in gold_alts:
        g = _normalize_text(gold)
        em = 1.0 if p == g and g != "" else 0.0
        cf = _chrf_score(p, g)
        if em > best_em:
            best_em = em
        if cf > best_cf:
            best_cf = cf
    return best_em, best_cf


def _parse_pred_items(pred_str, n_items):
    def _pad(items):
        items = list(items)
        if len(items) < n_items:
            items += [""] * (n_items - len(items))
        return items[:n_items]

    if not pred_str or not pred_str.strip():
        return [""] * n_items
    s = pred_str.strip()

    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return _pad([("" if x is None else str(x)).strip() for x in parsed])
    except Exception:
        pass

    lines = [re.sub(r"^\d+[\.\)]\s*", "", ln).strip() for ln in s.split("\n")]
    lines = [ln for ln in lines if ln]
    return _pad(lines)


# ---------------------------------------------------------------------------
# Aggregate over all rows in a split
# ---------------------------------------------------------------------------
def _aggregate(rows):
    total_points = sum(r["points"] for r in rows)
    if total_points == 0:
        return {"score": 0.0, "chrf": 0.0, "exact_match": 0.0}
    chrf_mean = sum(r["points"] * r["cf"] for r in rows) / total_points
    em_mean = sum(r["points"] * r["em"] for r in rows) / total_points
    return {
        "score": round(math.sqrt(chrf_mean * em_mean), 4),
        "chrf": round(chrf_mean, 4),
        "exact_match": round(em_mean, 4),
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@LOAD_DATASET.register_module()
class IOLAIDataset(BaseDataset):

    @staticmethod
    def load(path):
        path = get_data_path(path)
        test_df = pd.read_csv(os.path.join(path, "test.csv"), dtype=str).fillna("")
        sol_df = pd.read_csv(os.path.join(path, "solution.csv"), dtype=str).fillna("")

        merged = test_df.merge(
            sol_df[["id", "answer", "split", "points"]],
            on="id",
            how="inner",
        )

        dataset = Dataset.from_pandas(merged)
        return DatasetDict({"test": dataset})


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------
@ICL_EVALUATORS.register_module()
class IOLAIEvaluator(BaseEvaluator):

    def score(self, predictions, references, test_set):
        if len(predictions) != len(references):
            return {"error": "predictions and references have different length"}

        rows = []
        for i, (pred_str, ref_str) in enumerate(zip(predictions, references)):
            row = test_set[i]
            gold_list = json.loads(ref_str) if isinstance(ref_str, str) else ref_str
            is_multi = row.get("eval_type", "single") == "multi"
            pred_items = _parse_pred_items(pred_str, len(gold_list))

            em_scores, cf_scores = [], []
            for pred_item, gold_item in zip(pred_items, gold_list):
                alts = gold_item if is_multi else [gold_item]
                em, cf = _item_scores(pred_item, alts)
                em_scores.append(em)
                cf_scores.append(cf)

            n = len(em_scores)
            points_val = float(row["points"]) if str(row["points"]).strip() else 1.0
            rows.append({
                "em": sum(em_scores) / n,
                "cf": sum(cf_scores) / n,
                "points": points_val,
                "split": str(row["split"]).strip().lower(),
            })

        pub_rows = [r for r in rows if r["split"] == "public"]
        public = _aggregate(pub_rows)
        private = _aggregate(rows)

        return {
            "score": private["score"],
            "chrf": private["chrf"],
            "exact_match": private["exact_match"],
            "public_score": public["score"],
            "public_chrf": public["chrf"],
            "public_exact_match": public["exact_match"],
        }
