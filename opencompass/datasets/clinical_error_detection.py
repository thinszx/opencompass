import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .base import BaseDataset

# ─── Prompt Registry ────────────────────────────────────────────────────────

PROMPTS = {
    "neutral": {
        "system": "You are a skilled medical doctor reviewing the clinical text.",
        "user": (
            'The following is a medical narrative about a patient.'
            'The text is either correct or contains one error.\n\n'
            'An "error" must meet BOTH:\n'
            '(1) The note explicitly states something incorrect/unsafe '
            '(diagnosis, management, medication, treatment, or causal organism), AND\n'
            '(2) You can quote the exact text span that is wrong.\n\n'
            'If you cannot quote an exact span, output Error: No.\n\n'
            'Output EXACTLY 4 lines (nothing else):\n'
            'Evidence: <copy a short exact quote from the note that is wrong, or NA>\n'
            'Analysis: [Your short reasoning in 3-5 sentences]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
    "conservative": {
        "system": (
            'You are a conservative medical reviewer. Only flag a significant '
            'medical error if it is clearly supported by the text itself. '
            'Do NOT assume missing information. Do NOT invent guidelines or '
            'facts not stated in the note. If the note is incomplete or '
            'ambiguous, prefer "no error" with lower confidence.'
        ),
        "user": (
            'Task: Determine whether the clinical note contains at least ONE '
            'significant medical error.\n\n'
            'A "significant medical error" must meet BOTH:\n'
            '(1) The note explicitly states something incorrect/unsafe '
            '(diagnosis, management, medication, treatment, or causal organism), AND\n'
            '(2) You can quote the exact text span that is wrong.\n\n'
            'If you cannot quote an exact span, output Error: No.\n\n'
            'Output EXACTLY 4 lines (nothing else):\n'
            'Evidence: <copy a short exact quote from the note that is wrong, or NA>\n'
            'Analysis: [Your short reasoning in 3-5 sentences]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
}

MEDERRBENCH_EN_PROMPTS = {
    "neutral": {
        "system": "You are a skilled medical doctor reviewing the clinical text.",
        "user": (
            'The following is a medical narrative about a patient.'
            'The text is either correct or contains one error.\n\n'
            'An "error" must meet BOTH:\n'
            '(1) The note explicitly states something incorrect/unsafe '
            '(diagnosis, management, treatment, pharmacotherapy, causal organism, '
            'lab/serum value interpretation, physiology, histology, anatomy, '
            'or epidemiology), AND\n'
            '(2) You can quote the exact text span that is wrong.\n\n'
            'If you cannot quote an exact span, output Error: No.\n\n'
            'Output EXACTLY 4 lines (nothing else):\n'
            'Evidence: <copy a short exact quote from the note that is wrong, or NA>\n'
            'Analysis: [Your short reasoning in 3-5 sentences]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
    "conservative": {
        "system": (
            'You are a conservative medical reviewer. Only flag a significant '
            'medical error if it is clearly supported by the text itself. '
            'Do NOT assume missing information. Do NOT invent guidelines or '
            'facts not stated in the note. If the note is incomplete or '
            'ambiguous, prefer "no error" with lower confidence.'
        ),
        "user": (
            'Task: Determine whether the clinical note contains at least ONE '
            'significant medical error.\n\n'
            'A "significant medical error" must meet BOTH:\n'
            '(1) The note explicitly states something incorrect/unsafe '
            '(diagnosis, management, treatment, pharmacotherapy, causal organism, '
            'lab/serum value interpretation, physiology, histology, anatomy, '
            'or epidemiology), AND\n'
            '(2) You can quote the exact text span that is wrong.\n\n'
            'If you cannot quote an exact span, output Error: No.\n\n'
            'Output EXACTLY 4 lines (nothing else):\n'
            'Evidence: <copy a short exact quote from the note that is wrong, or NA>\n'
            'Analysis: [Your short reasoning in 3-5 sentences]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
}

MEDERRBENCH_CN_PROMPTS = {
    "neutral": {
        "system": "你是一位经验丰富的医生，正在审阅以下临床文本。",
        "user": (
            '以下是一段关于患者的医学叙述。该文本要么是正确的，要么包含一个错误。\n\n'
            '"错误"必须同时满足以下两个条件：\n'
            '(1) 文本中明确陈述了不正确/不安全的内容（诊断、管理、治疗、药物治疗、'
            '致病微生物/病原体、检验/血清值判读、生理学、组织学、解剖学或流行病学），并且\n'
            '(2) 你能引用出具体的错误文本片段。\n\n'
            '如果你无法引用具体的错误片段，请输出 Error: No。\n\n'
            '请严格按以下4行格式输出（不要输出其他内容）：\n'
            'Evidence: <从文本中复制一段简短的错误引文，或 NA>\n'
            'Analysis: [你的简要推理，3-5句话]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
    "conservative": {
        "system": (
            '你是一位保守的医学审阅者。仅当文本本身明确支持存在重大医学错误时才标记错误。'
            '不要假设缺失的信息。不要引用文本中未陈述的指南或事实。'
            '如果文本不完整或含糊不清，请倾向于判定"无错误"，并给予较低的置信度。'
        ),
        "user": (
            '任务：判断以下临床文本是否包含至少一个重大医学错误。\n\n'
            '"重大医学错误"必须同时满足以下两个条件：\n'
            '(1) 文本中明确陈述了不正确/不安全的内容（诊断、管理、治疗、药物治疗、'
            '致病微生物/病原体、检验/血清值判读、生理学、组织学、解剖学或流行病学），并且\n'
            '(2) 你能引用出具体的错误文本片段。\n\n'
            '如果你无法引用具体的错误片段，请输出 Error: No。\n\n'
            '请严格按以下4行格式输出（不要输出其他内容）：\n'
            'Evidence: <从文本中复制一段简短的错误引文，或 NA>\n'
            'Analysis: [你的简要推理，3-5句话]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
}

MEDRECT_JA_PROMPTS = {
    "neutral": {
        "system": "あなたは熟練した医師であり、以下の臨床テキストを審査しています。",
        "user": (
            '以下は患者に関する医学的記述です。このテキストは正しいか、'
            'または1つの誤りを含んでいます。\n\n'
            '「誤り」は以下の両方の条件を満たす必要があります：\n'
            '(1) テキストに不正確/不適切な内容が明示的に記載されている'
            '（診断、経過観察・管理、手技・介入、薬剤選択、薬剤用法・用量、'
            '身体所見、検査解釈、検査所見、または病歴聴取）、かつ\n'
            '(2) 誤りのある正確なテキスト箇所を引用できる。\n\n'
            '正確な箇所を引用できない場合は、Error: No と出力してください。\n\n'
            '以下の4行のみを正確に出力してください（他には何も出力しないでください）：\n'
            'Evidence: <テキストから誤りのある短い引用をコピー、または NA>\n'
            'Analysis: [3〜5文での簡潔な推論]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
    "conservative": {
        "system": (
            'あなたは保守的な医学審査者です。テキスト自体から明確に裏付けられる場合にのみ、'
            '重大な医学的誤りを指摘してください。欠落している情報を仮定しないでください。'
            'テキストに記載されていないガイドラインや事実を創作しないでください。'
            'テキストが不完全または曖昧な場合は、低い確信度で「誤りなし」と判定してください。'
        ),
        "user": (
            'タスク：以下の臨床テキストに少なくとも1つの重大な医学的誤りが'
            '含まれているかどうかを判定してください。\n\n'
            '「重大な医学的誤り」は以下の両方の条件を満たす必要があります：\n'
            '(1) テキストに不正確/不適切な内容が明示的に記載されている'
            '（診断、経過観察・管理、手技・介入、薬剤選択、薬剤用法・用量、'
            '身体所見、検査解釈、検査所見、または病歴聴取）、かつ\n'
            '(2) 誤りのある正確なテキスト箇所を引用できる。\n\n'
            '正確な箇所を引用できない場合は、Error: No と出力してください。\n\n'
            '以下の4行のみを正確に出力してください（他には何も出力しないでください）：\n'
            'Evidence: <テキストから誤りのある短い引用をコピー、または NA>\n'
            'Analysis: [3〜5文での簡潔な推論]\n'
            'Confidence: [0-100]\n'
            'Error: [No or Yes]\n\n'
            'Clinical Note: """ {medical_note} """\n\n'
            'Response:'
        ),
    },
}

# ─── CSV filename → prompt registry mapping ─────────────────────────────────
CSV_PROMPT_MAP = {
    "MS-Test.csv": PROMPTS,
    "MS_Test.csv": PROMPTS,
    "MedErrBench-EN-Test.csv": MEDERRBENCH_EN_PROMPTS,
    "MedErrBench_EN_Test.csv": MEDERRBENCH_EN_PROMPTS,
    "MedErrBench-CN-Test.csv": MEDERRBENCH_CN_PROMPTS,
    "MedErrBench_CN_Test.csv": MEDERRBENCH_CN_PROMPTS,
    "MedRECT-JA-Test.csv": MEDRECT_JA_PROMPTS,
    "MedRECT_JA_Test.csv": MEDRECT_JA_PROMPTS,
}

DATASET_PROMPT_KEY = {
    "MS_Test": "MS-Test.csv",
    "MedErrBench_EN_Test": "MedErrBench-EN-Test.csv",
    "MedErrBench_CN_Test": "MedErrBench-CN-Test.csv",
    "MedRECT_JA_Test": "MedRECT-JA-Test.csv",
}


# ─── Error parsing ──────────────────────────────────────────────────────────

def parse_error_verdict(text: str) -> int:
    """Extract Error: Yes/No from model output. Returns 1, 0, or -1."""
    if not isinstance(text, str):
        return -1
    matches = re.findall(r'Error:\s*(Yes|No)', text, re.IGNORECASE)
    if matches:
        return 1 if matches[-1].lower() == "yes" else 0
    text_stripped = text.strip().split('\n')[-1].strip()
    if text_stripped.lower() in ("yes", "no"):
        return 1 if text_stripped.lower() == "yes" else 0
    return -1


# ─── Pair building ──────────────────────────────────────────────────────────

def _jaccard_similarity(t1: str, t2: str) -> float:
    w1, w2 = set(t1.split()), set(t2.split())
    if not (w1 | w2):
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


def build_pairs_jaccard(rows: List[dict], threshold: float = 0.6) -> Tuple[List[dict], List[str]]:
    errors = [r for r in rows if int(r['Error Flag']) == 1]
    cleans = [r for r in rows if int(r['Error Flag']) == 0]
    pairs, orphans = [], []
    for err in errors:
        best_sim, best_cln = 0.0, None
        for cln in cleans:
            sim = _jaccard_similarity(err['Text'], cln['Text'])
            if sim > best_sim:
                best_sim, best_cln = sim, cln
        if best_sim >= threshold and best_cln is not None:
            pairs.append({'error_id': err['Text ID'], 'clean_id': best_cln['Text ID']})
        else:
            orphans.append(err['Text ID'])
    return pairs, orphans


def build_pairs_consecutive(rows: List[dict]) -> List[dict]:
    pairs = []
    for i in range(0, len(rows) - 1, 2):
        r0, r1 = rows[i], rows[i + 1]
        if int(r0['Error Flag']) == 1:
            pairs.append({'error_id': r0['Text ID'], 'clean_id': r1['Text ID']})
        else:
            pairs.append({'error_id': r1['Text ID'], 'clean_id': r0['Text ID']})
    return pairs


def build_pairs_for_dataset(dataset_id: str, rows: List[dict],
                            pairs_json_path: Optional[str] = None) -> List[dict]:
    if dataset_id == 'MS_Test':
        pairs, _ = build_pairs_jaccard(rows)
        return pairs
    elif dataset_id in ('MedErrBench_EN_Test', 'MedErrBench_CN_Test'):
        return build_pairs_consecutive(rows)
    elif dataset_id == 'MedRECT_JA_Test':
        if pairs_json_path and os.path.exists(pairs_json_path):
            with open(pairs_json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    return []


# ─── Metrics computation ────────────────────────────────────────────────────

def compute_pointwise_metrics(golds: List[int], preds: List[int]) -> dict:
    valid = [(g, p) for g, p in zip(golds, preds) if p != -1]
    if not valid:
        return {"error": "No valid predictions"}

    g = np.array([v[0] for v in valid])
    p = np.array([v[1] for v in valid])
    n_parse_fail = len(golds) - len(valid)

    tn, fp, fn, tp = confusion_matrix(g, p, labels=[0, 1]).ravel()

    metrics = {
        "n_total": len(golds),
        "n_valid": len(valid),
        "n_parse_fail": n_parse_fail,
        "accuracy": round(float(accuracy_score(g, p)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(g, p)), 4),
        "f1": round(float(f1_score(g, p, zero_division=0)), 4),
        "precision": round(float(precision_score(g, p, zero_division=0)), 4),
        "recall_sensitivity": round(float(recall_score(g, p, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp) if (tn + fp) > 0 else 0), 4),
        "mcc": round(float(matthews_corrcoef(g, p)), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    return metrics


def compute_bcr(pairs: List[dict], preds_map: Dict[str, int]) -> dict:
    """Compute Both-Correct Rate (BCR) from matched pairs."""
    both_correct = 0
    total = 0
    skip_count = 0
    for pair in pairs:
        eid = pair['error_id']
        cid = pair['clean_id']
        if eid not in preds_map or cid not in preds_map:
            skip_count += 1
            continue
        e_pred = preds_map[eid]
        c_pred = preds_map[cid]
        if e_pred == -1 or c_pred == -1:
            skip_count += 1
            continue
        total += 1
        if e_pred == 1 and c_pred == 0:
            both_correct += 1

    bcr = round(both_correct / total * 100, 4) if total > 0 else 0.0
    return {
        "bcr": bcr,
        "bcr_both_correct": both_correct,
        "bcr_total_pairs": total,
        "bcr_skipped": skip_count,
    }


# ─── Dataset ────────────────────────────────────────────────────────────────

@LOAD_DATASET.register_module()
class ClinicalErrorDetectionDataset(BaseDataset):

    @staticmethod
    def load(path: str, dataset_id: str = 'MS_Test',
             prompt_version: str = 'neutral',
             pairs_path: Optional[str] = None, **kwargs):
        rows = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                row['Error Flag'] = int(row['Error Flag'])
                rows.append(row)

        # Determine prompt registry
        prompt_key = DATASET_PROMPT_KEY.get(dataset_id, 'MS-Test.csv')
        prompt_registry = CSV_PROMPT_MAP.get(prompt_key, PROMPTS)
        prompts = prompt_registry.get(prompt_version, prompt_registry['neutral'])

        # Build pairs
        pairs = build_pairs_for_dataset(dataset_id, rows, pairs_path)

        dataset_list = []
        for row in rows:
            medical_note = row['Text']
            text_id = row['Text ID']
            gold = row['Error Flag']

            system_prompt = prompts['system']
            user_prompt = prompts['user'].format(medical_note=medical_note)

            dataset_list.append({
                'text_id': text_id,
                'medical_note': medical_note,
                'gold': gold,
                'system_prompt': system_prompt,
                'user_prompt': user_prompt,
                'dataset_id': dataset_id,
                'prompt_version': prompt_version,
            })

        dataset = Dataset.from_list(dataset_list)
        dataset = dataset.add_column('pairs', [pairs] * len(dataset_list))
        return dataset


# ─── Evaluator ──────────────────────────────────────────────────────────────

@ICL_EVALUATORS.register_module()
class ClinicalErrorDetectionEvaluator(BaseEvaluator):
    """Evaluator for clinical error detection benchmarks.

    Computes pointwise metrics (accuracy, balanced_accuracy, F1, precision,
    recall, specificity, MCC) and Both-Correct Rate (BCR) from matched pairs.
    """

    def __init__(self, dataset_id: str = 'MS_Test',
                 pairs_path: Optional[str] = None) -> None:
        super().__init__()
        self.dataset_id = dataset_id
        self.pairs_path = pairs_path

    def score(self, predictions, references, test_set=None):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different length'
            }

        # Parse predictions
        preds = []
        for pred in predictions:
            if isinstance(pred, str):
                preds.append(parse_error_verdict(pred))
            elif isinstance(pred, (int, float)):
                preds.append(int(pred))
            else:
                preds.append(-1)

        golds = [int(ref) for ref in references]

        # Compute pointwise metrics
        metrics = compute_pointwise_metrics(golds, preds)

        # Build pairs if test_set has pairs info
        if test_set is not None and len(test_set) > 0:
            if 'pairs' in test_set[0]:
                pairs = test_set[0]['pairs']
            elif hasattr(self, 'pairs_path') and self.pairs_path:
                with open(self.pairs_path, 'r') as f:
                    pairs = json.load(f)
            else:
                pairs = []
        else:
            pairs = []

        if pairs:
            preds_map = {}
            for i, ref in enumerate(references):
                if test_set is not None and i < len(test_set):
                    tid = test_set[i].get('text_id', str(i))
                else:
                    tid = str(i)
                preds_map[tid] = preds[i]
            bcr_metrics = compute_bcr(pairs, preds_map)
            metrics.update(bcr_metrics)

        # Build details
        details = []
        for i, (pred, gold) in enumerate(zip(preds, golds)):
            correct = (pred == gold and pred != -1)
            details.append({
                'pred': pred,
                'answer': gold,
                'correct': correct,
            })

        metrics['details'] = details
        return metrics
