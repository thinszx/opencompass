"""Clinical error-detection benchmark integration.

The benchmark is zero-shot and text-only. Pair indices are used only after
inference and are never included in a model prompt.
"""

import csv
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from datasets import Dataset, DatasetDict

from opencompass.openicl import BaseEvaluator
from opencompass.registry import LOAD_DATASET
from opencompass.utils import get_data_path
from opencompass.utils.fileio import download_url_to_file

from .base import BaseDataset


DATASET_FILES = {
    'ms': 'MS-Test.csv',
    'mederrbench_en': 'MedErrBench-EN-Test.csv',
    'mederrbench_cn': 'MedErrBench-CN-Test.csv',
    'medrect_ja': 'MedRECT-JA-Test.csv',
}

CLINICAL_ERROR_DETECTION_REVISION = (
    'd7eb086c324b473c43a9de86e0e653a25d729835')
CLINICAL_ERROR_DETECTION_SHA256 = {
    'MS-Test.csv': '782e40fb9249fc660e9cdb8c02bdcf552a0eae38ddd4e5fb8363f3dc1c9cbacf',
    'MedErrBench-EN-Test.csv': 'c563dee68061f1ad95e62dccd424a91fb89f969030d50bfda67cbd1394002542',
    'MedErrBench-CN-Test.csv': '79fcad4ed1c587904e2ad26f655c373ac7bcbe65cd867f5dcc09f76bc614655d',
    'MedRECT-JA-Test.csv': 'd6c2717b549e5696fb462e42f2958502432c00c54280c04b4c62e7969129efff',
    'MedRECT-JA-pairs.json': 'ed911558e254fa0622a4202d7a1f381deb9108885d3494a6273cf8bbe6233532',
}
DEFAULT_CLINICAL_ERROR_DETECTION_ROOT = (
    'opencompass/clinical_error_detection')

PROMPTS = {
    'ms': {
        'neutral': {
            'system': 'You are a skilled medical doctor reviewing the clinical text.',
            'user': '''The following is a medical narrative about a patient.The text is either correct or contains one error.

        An "error" must meet BOTH:
        (1) The note explicitly states something incorrect/unsafe (diagnosis, management, medication, treatment, or causal organism), AND
        (2) You can quote the exact text span that is wrong.

        If you cannot quote an exact span, output Error: No.

        Output EXACTLY 4 lines (nothing else):
        Evidence: <copy a short exact quote from the note that is wrong, or NA>
        Analysis: [Your short reasoning in 3-5 sentences]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
        'conservative': {
            'system': 'You are a conservative medical reviewer. Only flag a significant medical error if it is clearly supported by the text itself. Do NOT assume missing information. Do NOT invent guidelines or facts not stated in the note. If the note is incomplete or ambiguous, prefer "no error" with lower confidence.',
            'user': '''Task: Determine whether the clinical note contains at least ONE significant medical error.

        A "significant medical error" must meet BOTH:
        (1) The note explicitly states something incorrect/unsafe (diagnosis, management, medication, treatment, or causal organism), AND
        (2) You can quote the exact text span that is wrong.

        If you cannot quote an exact span, output Error: No.

        Output EXACTLY 4 lines (nothing else):
        Evidence: <copy a short exact quote from the note that is wrong, or NA>
        Analysis: [Your short reasoning in 3-5 sentences]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
    },
    'mederrbench_en': {
        'neutral': {
            'system': 'You are a skilled medical doctor reviewing the clinical text.',
            'user': '''The following is a medical narrative about a patient.The text is either correct or contains one error.

        An "error" must meet BOTH:
        (1) The note explicitly states something incorrect/unsafe (diagnosis, management, treatment, pharmacotherapy, causal organism, lab/serum value interpretation, physiology, histology, anatomy, or epidemiology), AND
        (2) You can quote the exact text span that is wrong.

        If you cannot quote an exact span, output Error: No.

        Output EXACTLY 4 lines (nothing else):
        Evidence: <copy a short exact quote from the note that is wrong, or NA>
        Analysis: [Your short reasoning in 3-5 sentences]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
        'conservative': {
            'system': 'You are a conservative medical reviewer. Only flag a significant medical error if it is clearly supported by the text itself. Do NOT assume missing information. Do NOT invent guidelines or facts not stated in the note. If the note is incomplete or ambiguous, prefer "no error" with lower confidence.',
            'user': '''Task: Determine whether the clinical note contains at least ONE significant medical error.

        A "significant medical error" must meet BOTH:
        (1) The note explicitly states something incorrect/unsafe (diagnosis, management, treatment, pharmacotherapy, causal organism, lab/serum value interpretation, physiology, histology, anatomy, or epidemiology), AND
        (2) You can quote the exact text span that is wrong.

        If you cannot quote an exact span, output Error: No.

        Output EXACTLY 4 lines (nothing else):
        Evidence: <copy a short exact quote from the note that is wrong, or NA>
        Analysis: [Your short reasoning in 3-5 sentences]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
    },
    'mederrbench_cn': {
        'neutral': {
            'system': '你是一位经验丰富的医生，正在审阅以下临床文本。',
            'user': '''以下是一段关于患者的医学叙述。该文本要么是正确的，要么包含一个错误。

        "错误"必须同时满足以下两个条件：
        (1) 文本中明确陈述了不正确/不安全的内容（诊断、管理、治疗、药物治疗、致病微生物/病原体、检验/血清值判读、生理学、组织学、解剖学或流行病学），并且
        (2) 你能引用出具体的错误文本片段。

        如果你无法引用具体的错误片段，请输出 Error: No。

        请严格按以下4行格式输出（不要输出其他内容）：
        Evidence: <从文本中复制一段简短的错误引文，或 NA>
        Analysis: [你的简要推理，3-5句话]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
        'conservative': {
            'system': '你是一位保守的医学审阅者。仅当文本本身明确支持存在重大医学错误时才标记错误。不要假设缺失的信息。不要引用文本中未陈述的指南或事实。如果文本不完整或含糊不清，请倾向于判定"无错误"，并给予较低的置信度。',
            'user': '''任务：判断以下临床文本是否包含至少一个重大医学错误。

        "重大医学错误"必须同时满足以下两个条件：
        (1) 文本中明确陈述了不正确/不安全的内容（诊断、管理、治疗、药物治疗、致病微生物/病原体、检验/血清值判读、生理学、组织学、解剖学或流行病学），并且
        (2) 你能引用出具体的错误文本片段。

        如果你无法引用具体的错误片段，请输出 Error: No。

        请严格按以下4行格式输出（不要输出其他内容）：
        Evidence: <从文本中复制一段简短的错误引文，或 NA>
        Analysis: [你的简要推理，3-5句话]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
    },
    'medrect_ja': {
        'neutral': {
            'system': 'あなたは熟練した医師であり、以下の臨床テキストを審査しています。',
            'user': '''以下は患者に関する医学的記述です。このテキストは正しいか、または1つの誤りを含んでいます。

        「誤り」は以下の両方の条件を満たす必要があります：
        (1) テキストに不正確/不適切な内容が明示的に記載されている（診断、経過観察・管理、手技・介入、薬剤選択、薬剤用法・用量、身体所見、検査解釈、検査所見、または病歴聴取）、かつ
        (2) 誤りのある正確なテキスト箇所を引用できる。

        正確な箇所を引用できない場合は、Error: No と出力してください。

        以下の4行のみを正確に出力してください（他には何も出力しないでください）：
        Evidence: <テキストから誤りのある短い引用をコピー、または NA>
        Analysis: [3〜5文での簡潔な推論]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
        'conservative': {
            'system': 'あなたは保守的な医学審査者です。テキスト自体から明確に裏付けられる場合にのみ、重大な医学的誤りを指摘してください。欠落している情報を仮定しないでください。テキストに記載されていないガイドラインや事実を創作しないでください。テキストが不完全または曖昧な場合は、低い確信度で「誤りなし」と判定してください。',
            'user': '''タスク：以下の臨床テキストに少なくとも1つの重大な医学的誤りが含まれているかどうかを判定してください。

        「重大な医学的誤り」は以下の両方の条件を満たす必要があります：
        (1) テキストに不正確/不適切な内容が明示的に記載されている（診断、経過観察・管理、手技・介入、薬剤選択、薬剤用法・用量、身体所見、検査解釈、検査所見、または病歴聴取）、かつ
        (2) 誤りのある正確なテキスト箇所を引用できる。

        正確な箇所を引用できない場合は、Error: No と出力してください。

        以下の4行のみを正確に出力してください（他には何も出力しないでください）：
        Evidence: <テキストから誤りのある短い引用をコピー、または NA>
        Analysis: [3〜5文での簡潔な推論]
        Confidence: [0-100]
        Error: [No or Yes]

        Clinical Note: \"\"\" {medical_note} \"\"\"

        Response:''',
        },
    },
}


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ensure_clinical_error_detection_data(
        data_root: str = DEFAULT_CLINICAL_ERROR_DETECTION_ROOT,
        download: bool = True) -> str:
    """Return a verified local data root, downloading absent defaults."""
    root = Path(data_root)
    for filename, expected_sha256 in CLINICAL_ERROR_DETECTION_SHA256.items():
        target = root / filename
        if target.is_file():
            if _sha256(target) != expected_sha256:
                raise RuntimeError(
                    f'Clinical error-detection artifact is corrupt: {target}')
            continue
        if not download:
            raise FileNotFoundError(
                f'Required clinical error-detection artifact not found: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        url = (f'https://raw.githubusercontent.com/healthylaife/'
               f'paired-clinical-eval/{CLINICAL_ERROR_DETECTION_REVISION}/'
               f'data/{filename}')
        download_url_to_file(
            url, str(target), hash_prefix=expected_sha256, progress=False)
    return str(root)


def parse_error_verdict(text: str) -> int:
    """Parse the official hosted-model verdict format."""
    matches = re.findall(r'Error:\s*[\[\(\*"\'`]*\s*(Yes|No)\b', text,
                         re.IGNORECASE)
    if matches:
        return 1 if matches[-1].lower() == 'yes' else 0
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        last = lines[-1].strip('[](){}*"\'` ').lower()
        if last in ('yes', 'no'):
            return 1 if last == 'yes' else 0
    return -1


def _read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    required = {'Text ID', 'Text', 'Error Flag'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(
            f'Clinical error-detection file {path!r} must contain CSV fields '
            f'{sorted(required)} and at least one row')
    return rows


def _resolve_data_file(data_root: str, filename: str) -> str:
    candidate = str(Path(data_root) / filename)
    if Path(data_root).is_absolute():
        if not Path(candidate).is_file():
            raise FileNotFoundError(
                f'Required clinical error-detection artifact not found: {candidate}')
        return candidate
    return get_data_path(candidate)


def load_clinical_error_rows(data_root: str, dataset_name: str) -> List[Dict]:
    if dataset_name not in DATASET_FILES:
        raise ValueError(
            f'Unsupported clinical error-detection dataset {dataset_name!r}')
    if (os.environ.get('CLINICAL_ERROR_DETECTION_DATA_DIR') is None
            and Path(data_root) == Path(
                DEFAULT_CLINICAL_ERROR_DETECTION_ROOT)):
        data_root = ensure_clinical_error_detection_data(data_root)
    path = _resolve_data_file(data_root, DATASET_FILES[dataset_name])
    rows = _read_rows(path)
    result = []
    for row in rows:
        result.append({
            'sample_id': row['Text ID'],
            'medical_note': row['Text'],
            'label': int(row['Error Flag']),
            'error_type': row.get('Error Type') or '',
            'error_sentence': row.get('Error Sentence') or '',
            'corrected_sentence': row.get('Corrected Sentence') or '',
        })
    return result


def _jaccard_similarity(left: str, right: str) -> float:
    left_words = set(left.split())
    right_words = set(right.split())
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def _build_ms_pairs(rows: Sequence[Dict], threshold: float = 0.6) -> List[Dict]:
    errors = [row for row in rows if row['label'] == 1]
    cleans = [row for row in rows if row['label'] == 0]
    pairs = []
    used_clean_ids = set()
    for error in errors:
        best_similarity = 0.0
        best_clean = None
        for clean in cleans:
            similarity = _jaccard_similarity(error['medical_note'],
                                             clean['medical_note'])
            if similarity > best_similarity:
                best_similarity = similarity
                best_clean = clean
        if best_similarity >= threshold and best_clean is not None:
            pairs.append({
                'error_id': error['sample_id'],
                'clean_id': best_clean['sample_id'],
            })
            used_clean_ids.add(best_clean['sample_id'])
    return pairs


def _build_adjacent_pairs(rows: Sequence[Dict]) -> List[Dict]:
    pairs = []
    for index in range(0, len(rows) - 1, 2):
        first, second = rows[index], rows[index + 1]
        if first['label'] == 1:
            pairs.append({
                'error_id': first['sample_id'],
                'clean_id': second['sample_id'],
            })
        else:
            pairs.append({
                'error_id': second['sample_id'],
                'clean_id': first['sample_id'],
            })
    return pairs


def load_pair_index(data_root: str, dataset_name: str) -> List[Dict[str, str]]:
    rows = load_clinical_error_rows(data_root, dataset_name)
    if dataset_name == 'ms':
        return _build_ms_pairs(rows)
    if dataset_name in ('mederrbench_en', 'mederrbench_cn'):
        return _build_adjacent_pairs(rows)
    pair_path = _resolve_data_file(data_root, 'MedRECT-JA-pairs.json')
    with open(pair_path, encoding='utf-8') as handle:
        pairs = json.load(handle)
    if not isinstance(pairs, list):
        raise ValueError('MedRECT-JA pair index must be a JSON list')
    return pairs


@LOAD_DATASET.register_module()
class ClinicalErrorDetectionDataset(BaseDataset):

    @staticmethod
    def load(data_root: str, dataset_name: str, prompt_style: str = 'neutral'):
        if prompt_style not in ('neutral', 'conservative'):
            raise ValueError(
                f'Unsupported prompt style {prompt_style!r}; expected neutral '
                'or conservative')
        rows = load_clinical_error_rows(data_root, dataset_name)
        prompt = PROMPTS[dataset_name][prompt_style]
        for row in rows:
            row['prompt'] = prompt['user'].format(
                medical_note=row['medical_note'])
            row['system_prompt'] = prompt['system']
            row['prompt_style'] = prompt_style
        dataset = Dataset.from_list(rows)
        return DatasetDict({'test': dataset, 'train': dataset})


def _safe_rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _matthews_correlation(tp: int, fp: int, tn: int, fn: int) -> float:
    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return numerator / denominator if denominator else 0.0


def _pointwise_metrics(golds: Sequence[int], preds: Sequence[int],
                       error_types: Optional[Sequence[str]] = None) -> Dict:
    valid = [(gold, pred) for gold, pred in zip(golds, preds) if pred != -1]
    if not valid:
        return {'error': 'No valid predictions'}
    gold_values = [gold for gold, _ in valid]
    pred_values = [pred for _, pred in valid]
    tp = sum(gold == 1 and pred == 1 for gold, pred in valid)
    fp = sum(gold == 0 and pred == 1 for gold, pred in valid)
    tn = sum(gold == 0 and pred == 0 for gold, pred in valid)
    fn = sum(gold == 1 and pred == 0 for gold, pred in valid)
    metrics = {
        'n_total': len(golds),
        'n_valid': len(valid),
        'n_parse_fail': len(golds) - len(valid),
        'accuracy': round(_safe_rate(tp + tn, len(valid)), 4),
        'balanced_accuracy': round(
            (_safe_rate(tp, tp + fn) + _safe_rate(tn, tn + fp)) / 2, 4),
        'f1': round(_safe_rate(2 * tp, 2 * tp + fp + fn), 4),
        'precision': round(_safe_rate(tp, tp + fp), 4),
        'recall_sensitivity': round(_safe_rate(tp, tp + fn), 4),
        'specificity': round(_safe_rate(tn, tn + fp), 4),
        'mcc': round(_matthews_correlation(tp, fp, tn, fn), 4),
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
    }
    if error_types is not None:
        per_type = {}
        for error_type in sorted({value for value in error_types if value}):
            indices = [
                index for index, value in enumerate(error_types)
                if value == error_type and preds[index] != -1
            ]
            if indices:
                type_gold = [golds[index] for index in indices]
                type_pred = [preds[index] for index in indices]
                type_tp = sum(
                    gold == 1 and pred == 1
                    for gold, pred in zip(type_gold, type_pred))
                per_type[error_type] = {
                    'n': len(indices),
                    'accuracy': round(
                        _safe_rate(
                            sum(gold == pred for gold, pred in
                                zip(type_gold, type_pred)), len(indices)), 4),
                    'recall': round(_safe_rate(
                        type_tp, sum(gold == 1 for gold in type_gold)), 4),
                }
        metrics['per_error_type'] = per_type
    return metrics


def _classify_pair(error_pred: int, clean_pred: int) -> str:
    if error_pred == 1 and clean_pred == 0:
        return 'both_correct'
    if error_pred == 1 and clean_pred == 1:
        return 'pattern_11'
    if error_pred == 0 and clean_pred == 0:
        return 'pattern_00'
    return 'both_wrong'


def _pairwise_metrics(classifications: Sequence[str]) -> Dict[str, float]:
    if not classifications:
        return {'BCR': 0.0, 'P11': 0.0, 'P00': 0.0, 'P01': 0.0, 'N': 0}
    counts = Counter(classifications)
    total = len(classifications)
    return {
        'BCR': counts.get('both_correct', 0) / total * 100,
        'P11': counts.get('pattern_11', 0) / total * 100,
        'P00': counts.get('pattern_00', 0) / total * 100,
        'P01': counts.get('both_wrong', 0) / total * 100,
        'N': total,
    }


def _random_bcr_metrics(pairs: Sequence[Dict], preds: Dict[str, int],
                        accuracy: float, seed: int = 42,
                        bootstrap: int = 100) -> Dict[str, float]:
    rng = random.Random(seed)
    bcrs = []
    pattern_11 = []
    pattern_00 = []
    pattern_01 = []
    for _ in range(bootstrap):
        classifications = []
        for pair in pairs:
            error_pred = preds.get(pair['error_id'], -1)
            clean_pred = preds.get(pair['clean_id'], -1)
            if error_pred == -1:
                error_pred = 1 if rng.random() < accuracy else 0
            if clean_pred == -1:
                clean_pred = 1 if rng.random() < accuracy else 0
            classifications.append(_classify_pair(error_pred, clean_pred))
        metrics = _pairwise_metrics(classifications)
        bcrs.append(metrics['BCR'])
        pattern_11.append(metrics['P11'])
        pattern_00.append(metrics['P00'])
        pattern_01.append(metrics['P01'])

    def percentile(values: Sequence[float], quantile: float) -> float:
        ordered = sorted(values)
        position = (len(ordered) - 1) * quantile
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (
            position - lower)

    return {
        'BCR_mean': sum(bcrs) / len(bcrs),
        'BCR_lo': percentile(bcrs, 0.025),
        'BCR_hi': percentile(bcrs, 0.975),
        'P11_mean': sum(pattern_11) / len(pattern_11),
        'P00_mean': sum(pattern_00) / len(pattern_00),
        'P01_mean': sum(pattern_01) / len(pattern_01),
    }


def _extract_evidence(generation: str) -> Optional[str]:
    match = re.search(r'Evidence:\s*"(.+?)"', generation, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r'Evidence:\s*(.+?)(?:\s*\n|Analysis:)', generation,
                      re.DOTALL)
    if match:
        evidence = match.group(1).strip().strip('"')
        if evidence and evidence.upper() != 'NA':
            return evidence
    return None


def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= char <= '\u9fff' or
               '\u3040' <= char <= '\u30ff' for char in text)


def _evidence_is_match(evidence: str, reference: str, threshold: float = 0.6,
                       language: str = 'en') -> bool:
    if not evidence or not reference:
        return False
    if evidence.lower() in reference.lower() or reference.lower() in evidence.lower():
        return True
    if language in ('zh', 'ja') or _has_cjk(evidence) or _has_cjk(reference):
        evidence_chars = set(evidence.replace(' ', ''))
        reference_chars = set(reference.replace(' ', ''))
        coverage = (len(evidence_chars & reference_chars) /
                    len(evidence_chars) if evidence_chars else 0.0)
    else:
        evidence_words = set(re.findall(r'\w+', evidence.lower()))
        reference_words = set(re.findall(r'\w+', reference.lower()))
        coverage = (len(evidence_words & reference_words) /
                    len(evidence_words) if evidence_words else 0.0)
    return coverage >= threshold


def _eca_metrics(pairs: Sequence[Dict], rows_by_id: Dict[str, Dict],
                 predictions_by_id: Dict[str, str],
                 language: str) -> Dict:
    counts = Counter()
    details = []
    for pair in pairs:
        error_pred = parse_error_verdict(predictions_by_id.get(pair['error_id'], ''))
        clean_pred = parse_error_verdict(predictions_by_id.get(pair['clean_id'], ''))
        if error_pred != 1 or clean_pred != 1:
            continue
        row = rows_by_id.get(pair['error_id'])
        if row is None or not row['error_sentence']:
            counts['X_no_csv'] += 1
            continue
        true_positive_evidence = _extract_evidence(
            predictions_by_id.get(pair['error_id'], ''))
        false_positive_evidence = _extract_evidence(
            predictions_by_id.get(pair['clean_id'], ''))
        if not true_positive_evidence or not false_positive_evidence:
            counts['X_no_ev'] += 1
            continue
        true_positive_hit = _evidence_is_match(
            true_positive_evidence, row['error_sentence'], language=language)
        false_positive_hit = (
            _evidence_is_match(false_positive_evidence,
                               row['corrected_sentence'], language=language)
            if row['corrected_sentence'] else False)
        evidence_similarity = _evidence_is_match(
            true_positive_evidence, false_positive_evidence, threshold=0.4,
            language=language)
        details.append({
            'error_id': pair['error_id'],
            'tp_hit': true_positive_hit,
            'fp_hit': false_positive_hit,
        })
        if true_positive_hit and false_positive_hit:
            counts['A'] += 1
        elif true_positive_hit:
            counts['B'] += 1
        elif false_positive_hit:
            counts['C'] += 1
        elif evidence_similarity:
            counts['D'] += 1
        else:
            counts['E'] += 1
    if not details:
        return {'ECA_error': 'No valid ECA denominator'}
    valid_count = sum(counts[key] for key in 'ABCDE')
    return {
        'TP_loc': sum(detail['tp_hit'] for detail in details) /
                  len(details) * 100,
        'FP_corr': sum(detail['fp_hit'] for detail in details) /
                   len(details) * 100,
        'Cat_A': counts['A'],
        'Cat_B': counts['B'],
        'Cat_C': counts['C'],
        'Cat_D': counts['D'],
        'Cat_E': counts['E'],
        'X_no_ev': counts['X_no_ev'],
        'X_no_csv': counts['X_no_csv'],
        'n_11': len(details) + counts['X_no_ev'] + counts['X_no_csv'],
        'n_valid': valid_count,
    }


class ClinicalErrorDetectionEvaluator(BaseEvaluator):

    def __init__(self, data_root: str, dataset_name: str, seed: int = 42,
                 **kwargs):
        super().__init__(**kwargs)
        self.data_root = data_root
        self.dataset_name = dataset_name
        self.seed = seed
        self.pairs = load_pair_index(data_root, dataset_name)

    def score(self, predictions: Sequence[str], references: Sequence[int],
              test_set: Dataset):
        if len(predictions) != len(references) or len(predictions) != len(test_set):
            raise ValueError(
                'Predictions, references, and test samples must have equal length')
        rows = list(test_set)
        sample_ids = [row['sample_id'] for row in rows]
        golds = [int(reference) for reference in references]
        error_types = [row['error_type'] for row in rows]
        preds = [parse_error_verdict(prediction) for prediction in predictions]
        pointwise = _pointwise_metrics(golds, preds, error_types)
        if 'error' in pointwise:
            raise ValueError(pointwise['error'])

        pred_by_id = dict(zip(sample_ids, preds))
        predictions_by_id = dict(zip(sample_ids, predictions))
        rows_by_id = {row['sample_id']: row for row in rows}
        valid_pairs = [
            pair for pair in self.pairs
            if pair['error_id'] in pred_by_id and pair['clean_id'] in pred_by_id
        ]
        skip_classifications = [
            _classify_pair(pred_by_id[pair['error_id']],
                           pred_by_id[pair['clean_id']])
            for pair in valid_pairs
            if pred_by_id[pair['error_id']] != -1
            and pred_by_id[pair['clean_id']] != -1
        ]
        if not skip_classifications:
            raise ValueError('No valid prediction pairs')
        skip_metrics = _pairwise_metrics(skip_classifications)
        valid_pointwise_count = sum(pred != -1 for pred in preds)
        accuracy_on_valid = sum(gold == pred for gold, pred in zip(
            golds, preds) if pred != -1) / valid_pointwise_count
        random_metrics = _random_bcr_metrics(
            valid_pairs, pred_by_id, accuracy_on_valid, self.seed)
        language = {
            'ms': 'en',
            'mederrbench_en': 'en',
            'mederrbench_cn': 'zh',
            'medrect_ja': 'ja',
        }[self.dataset_name]
        eca_metrics = _eca_metrics(
            valid_pairs, rows_by_id, predictions_by_id, language)
        metrics = {
            **pointwise,
            **skip_metrics,
            'Skipped': len(valid_pairs) - len(skip_classifications),
            **random_metrics,
            'pred1': sum(pred == 1 for pred in preds) / len(preds),
        }
        if 'ECA_error' in eca_metrics:
            metrics.update(eca_metrics)
        else:
            metrics['ECA'] = eca_metrics
        metrics['details'] = [{
            'sample_id': sample_id,
            'gold': gold,
            'pred_error': pred,
        } for sample_id, gold, pred in zip(sample_ids, golds, preds)]
        return metrics
