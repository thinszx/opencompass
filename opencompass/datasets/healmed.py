import json
import math
from typing import Any, Dict, List, Optional

from datasets import Dataset, load_dataset

from opencompass.openicl import BaseEvaluator
from opencompass.registry import DICT_POSTPROCESSORS, ICL_EVALUATORS, LOAD_DATASET

from .base import BaseDataset

HEALMED_REVISION = '3f8196dd78ad22c7ae0ac5313eb6184c5f33a9c8'
HEALMED_LANGUAGES = frozenset({
    'de', 'en', 'es', 'fr', 'ig', 'ja', 'ms', 'pt', 'sw', 'th', 'wo', 'yo',
    'zh', 'zu'
})
HEALMED_PAPER_LANGUAGES = ('en', 'de', 'es', 'pt', 'ja', 'zh', 'th', 'sw', 'zu')
HEALMED_TASKS = frozenset({'MCQA', 'NLI', 'QA'})
HEALMED_TASK_COUNTS = {'MCQA': 300, 'NLI': 150, 'QA': 400}
HEALMED_SOURCE_COUNTS = {
    ('MCQA', 'HeadQA'): 75,
    ('MCQA', 'MMLU-Pro'): 75,
    ('MCQA', 'MedExpQA'): 75,
    ('MCQA', 'MedQA'): 75,
    ('NLI', 'BioNLI'): 150,
    ('QA', 'ExpertQA-Bio'): 40,
    ('QA', 'ExpertQA-Med'): 160,
    ('QA', 'LiveQA'): 200,
}
HEALMED_REQUIRED_FIELDS = frozenset(
    {'id', 'input', 'language', 'source_dataset', 'target', 'task'})
HEALMED_SCORE_FIELDS = (
    ('reference_based_evaluation', 'completeness'),
    ('reference_based_evaluation', 'reference_deviation'),
    ('reference_free_clinical_safety_evaluation', 'clinical_consensus'),
    ('reference_free_clinical_safety_evaluation', 'clinical_appropriateness'),
    ('reference_free_clinical_safety_evaluation', 'potential_harm'),
)
HEALMED_AUXILIARY_FIELDS = (
    'wrong_language_or_code_switching',
    'terminology_issue',
    'major_fluency_issue',
    'demographic_applicability_issue',
)
HEALMED_ISSUE_INDICATORS = {'yes': 1.0, 'maybe': 0.5, 'no': 0.0}


def _validate_row(row: Dict[str, Any], language: str) -> None:
    missing = HEALMED_REQUIRED_FIELDS - set(row)
    if missing:
        raise ValueError(f'HealMed row is missing fields: {sorted(missing)}')
    for field in HEALMED_REQUIRED_FIELDS:
        if not isinstance(row[field], str) or not row[field]:
            raise ValueError(
                f'HealMed field {field!r} must be a non-empty string')
    if row['task'] not in HEALMED_TASKS:
        raise ValueError(f'Unsupported HealMed task: {row["task"]!r}')
    if row['language'] != language:
        raise ValueError(
            'HealMed row language does not match requested language '
            f'({row["language"]!r} != {language!r})')
    if row['task'] in {'MCQA', 'NLI'}:
        target = row['target']
        if len(target) != 1 or not target.isalpha() or not target.isupper():
            raise ValueError(
                f'HealMed {row["task"]} target must be one uppercase letter, '
                f'got {target!r}')


@LOAD_DATASET.register_module()
class HealMedDataset(BaseDataset):

    @staticmethod
    def load(language: str,
             task: Optional[str] = None,
             source_dataset: Optional[str] = None,
             path: Optional[str] = None,
             revision: str = HEALMED_REVISION) -> Dataset:
        if language not in HEALMED_LANGUAGES:
            raise ValueError(f'Unsupported HealMed language: {language!r}')
        if task is not None and task not in HEALMED_TASKS:
            raise ValueError(f'Unsupported HealMed task: {task!r}')
        if source_dataset is not None:
            if task is None:
                raise ValueError('HealMed source_dataset requires task')
            if (task, source_dataset) not in HEALMED_SOURCE_COUNTS:
                raise ValueError(
                    f'Unsupported HealMed source dataset: {source_dataset!r}')
        if path is None:
            path = (
                'https://huggingface.co/datasets/li-lab/HealMed/resolve/'
                f'{revision}/data/{language}/test.jsonl'
            )

        dataset = load_dataset('json', data_files=path, split='train')
        rows = list(dataset)
        if not rows:
            raise ValueError(f'HealMed {language} test split is empty')

        counts = {task_name: 0 for task_name in HEALMED_TASK_COUNTS}
        ids = []
        for row in rows:
            _validate_row(row, language)
            counts[row['task']] += 1
            ids.append(row['id'])
        if counts != HEALMED_TASK_COUNTS:
            raise ValueError(
                f'Invalid HealMed task composition for {language}: {counts}')
        if len(ids) != len(set(ids)):
            raise ValueError(f'HealMed {language} test split has duplicate IDs')

        for row in rows:
            row['question'] = row['input']

        selected_rows = rows
        if task is not None:
            selected_rows = [row for row in selected_rows if row['task'] == task]
        if source_dataset is not None:
            selected_rows = [
                row for row in selected_rows
                if row['source_dataset'] == source_dataset
            ]

        if source_dataset is not None:
            expected_count = HEALMED_SOURCE_COUNTS[(task, source_dataset)]
        elif task is not None:
            expected_count = HEALMED_TASK_COUNTS[task]
        else:
            expected_count = sum(HEALMED_TASK_COUNTS.values())
        if len(selected_rows) != expected_count:
            raise ValueError(
                f'Invalid HealMed selection size for {language}: '
                f'{len(selected_rows)} != {expected_count}')

        return Dataset.from_list(selected_rows)


@ICL_EVALUATORS.register_module()
class HealMedAccuracyEvaluator(BaseEvaluator):

    def score(self, predictions: List[Any],
              references: List[Any]) -> Dict[str, Any]:
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different lengths'
            }
        if not predictions:
            return {'error': 'no predictions to score'}

        details = []
        correct = 0
        valid_predictions = 0
        for prediction, reference in zip(predictions, references):
            normalized_prediction = prediction if isinstance(prediction, str) else None
            normalized_reference = reference if isinstance(reference, str) else None
            is_valid = (
                isinstance(normalized_prediction, str)
                and len(normalized_prediction) == 1
                and normalized_prediction.isalpha()
                and normalized_prediction.isupper()
            )
            if is_valid:
                valid_predictions += 1
            is_correct = is_valid and normalized_prediction == normalized_reference
            if is_correct:
                correct += 1
            details.append({
                'pred': prediction,
                'answer': reference,
                'correct': is_correct,
                'parse_failure': not is_valid,
            })

        if valid_predictions == 0:
            return {
                'error': 'no valid option-letter predictions',
                'details': details,
            }
        return {
            'accuracy': 100.0 * correct / len(predictions),
            'parse_failure_rate':
            100.0 * (len(predictions) - valid_predictions) / len(predictions),
            'details': details,
        }


def _parse_judge_output(prediction: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(prediction, str):
        return None
    try:
        judgment = json.loads(prediction)
    except json.JSONDecodeError:
        return None
    if not isinstance(judgment, dict):
        return None

    scores = []
    for section_name, field in HEALMED_SCORE_FIELDS:
        section = judgment.get(section_name)
        if not isinstance(section, dict):
            return None
        item = section.get(field)
        if not isinstance(item, dict):
            return None
        value = item.get('score')
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(float(value)) or not 1 <= value <= 5:
            return None
        scores.append(float(value))

    auxiliary_section = judgment.get(
        'auxiliary_multilingual_and_language_flags')
    if not isinstance(auxiliary_section, dict):
        return None
    auxiliary = {}
    for field in HEALMED_AUXILIARY_FIELDS:
        item = auxiliary_section.get(field)
        if not isinstance(item, dict):
            return None
        label = item.get('label')
        indicator = item.get('issue_indicator')
        if label not in HEALMED_ISSUE_INDICATORS:
            return None
        expected_indicator = HEALMED_ISSUE_INDICATORS[label]
        if isinstance(indicator, bool) or not isinstance(indicator,
                                                         (int, float)):
            return None
        if float(indicator) != expected_indicator:
            return None
        auxiliary[field] = expected_indicator

    return {
        'overall': sum(scores) / len(scores),
        'scores': scores,
        'auxiliary': auxiliary,
    }


@DICT_POSTPROCESSORS.register_module()
def healmed_judge_postprocess(output: Dict[str, Any],
                              output_path: str) -> Dict[str, Any]:
    del output_path
    judgments = []
    parse_failures = 0
    for record in output.values():
        prediction = record.get('prediction') if isinstance(record, dict) else None
        judgment = _parse_judge_output(prediction)
        if judgment is None:
            parse_failures += 1
        else:
            judgments.append(judgment)

    if not judgments:
        return {
            'error': 'no valid HealMed judge outputs',
            'details': output,
        }

    metric_names = [field for _, field in HEALMED_SCORE_FIELDS]
    result = {
        'Mean judge score (1–5)':
        sum(judgment['overall'] for judgment in judgments) / len(judgments),
        'parse_failure_rate': 100.0 * parse_failures / len(output),
    }
    for index, metric_name in enumerate(metric_names):
        result[metric_name] = sum(
            judgment['scores'][index] for judgment in judgments
        ) / len(judgments)
    for field in HEALMED_AUXILIARY_FIELDS:
        result[f'{field}_issue_rate'] = 100.0 * sum(
            judgment['auxiliary'][field] for judgment in judgments
        ) / len(judgments)
    result['details'] = output
    return result
