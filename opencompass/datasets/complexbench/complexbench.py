import json
import os
import re
import time
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List, Optional

from datasets import Dataset
from mmengine.config import ConfigDict

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import build_model_from_cfg, get_data_path
from opencompass.utils.logging import get_logger

from ..base import BaseDataset

logger = get_logger(__name__)


@LOAD_DATASET.register_module()
class ComplexBenchDataset(BaseDataset):
    """Dataset loader for ComplexBench.

    Loads the data_final.json dataset containing 1150 instruction instances
    with scoring questions, constraint dimensions, and composition types.
    """

    @staticmethod
    def load(path: str, **kwargs) -> Dataset:
        path = get_data_path(path)
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        rows = []
        for entry in data:
            rows.append({
                'main_id': entry['main_id'],
                'group': entry.get('group', ''),
                'idx_in_group': entry.get('idx_in_group', 0),
                'instruction': entry.get('instruction', ''),
                'instruction_en': entry.get('instruction_en', ''),
                'task_types': entry.get('task_types', ''),
                'constraint_dimensions': entry.get('constraint_dimensions', []),
                'composition_types': entry.get('composition_types', []),
                'category': entry.get('category', ''),
                'scoring_questions': entry.get('scoring_questions', []),
            })

        return Dataset.from_list(rows)

    def __init__(self, reader_cfg=None, **kwargs):
        if reader_cfg is None:
            reader_cfg = {}
        super().__init__(reader_cfg=reader_cfg, **kwargs)


def _load_jsonl(file_path):
    _data = []
    with open(file_path, 'r') as f:
        for data_line in f:
            _data.append(json.loads(data_line))
    return _data


def _get_rely_judgment(entry):
    point_judges_rely = deepcopy(entry['point_judges'])
    for i, q in enumerate(entry['scoring_questions']):
        for dep in q['dep']:
            if entry['point_judges'][dep] == False:  # noqa: E712
                point_judges_rely[i] = False
    entry['point_judges_rely'] = point_judges_rely
    return entry


def _get_selection_depth(entry):
    depth = 0
    for q in entry['scoring_questions']:
        if 'Selection' in q['composition_types']:
            depth += 1
    return depth


def _get_nested_method(entry):
    key = "_".join(sorted(entry['composition_types']))
    return key


Lexical = ["Word Matching", "Keywords"]
Structure = ["JSON Format", "Markdown Format", "Bullets Format", "Length",
             "Start with", "End with", "Punctuation", "Template"]
Semantic = ["Language Style", "Personalization", "Topic", "Sentiment"]
Utillity = ["Helpfulness", "Target Language", "Supportiveness",
            "Consistency", "Factuality"]


def _get_type(text):
    if text in Lexical:
        return "Lexical"
    if text in Structure:
        return "Structure"
    if text in Semantic:
        return "Semantic"
    if text in Utillity:
        return "Utillity"
    return "Others"


def _aggregation(_data):
    categories_cnt = {}
    categories_acc = {}

    categories_avg_cnt = {}
    categories_avg_acc = {}

    constraint_types_and_composition_types_cnt = {}
    constraint_types_and_composition_types_acc = {}

    each_cnt = {}
    each_acc = {}

    task_types_cnt = {}
    task_types_acc = {}

    nested_methods_cnt = {}
    nested_methods_acc = {}

    count_true = 0
    count_false = 0

    for entry in _data:
        for i, p in enumerate(entry['scoring_questions']):
            for constraint in p['constraint_dimensions']:
                type_val = _get_type(constraint)
                constraint_types_and_composition_types_cnt[type_val] = (
                    constraint_types_and_composition_types_cnt.get(type_val, 0) + 1)
                each_cnt[constraint] = each_cnt.get(constraint, 0) + 1
                if entry['point_judges_rely'][i]:
                    constraint_types_and_composition_types_acc[type_val] = (
                        constraint_types_and_composition_types_acc.get(type_val, 0) + 1)
                    each_acc[constraint] = each_acc.get(constraint, 0) + 1

            for composition in p['composition_types']:
                constraint_types_and_composition_types_cnt[composition] = (
                    constraint_types_and_composition_types_cnt.get(composition, 0) + 1)
                each_cnt[composition] = each_cnt.get(composition, 0) + 1
                if entry['point_judges_rely'][i]:
                    constraint_types_and_composition_types_acc[composition] = (
                        constraint_types_and_composition_types_acc.get(composition, 0) + 1)
                    each_acc[composition] = each_acc.get(composition, 0) + 1

        category_avg = entry['category'].split("_")[0]
        nested_method = _get_nested_method(entry)
        categories_cnt[entry['category']] = (
            categories_cnt.get(entry['category'], 0) + len(entry['scoring_questions']))
        categories_avg_cnt[category_avg] = (
            categories_avg_cnt.get(category_avg, 0) + len(entry['scoring_questions']))
        task_types_cnt[entry['task_types']] = (
            task_types_cnt.get(entry['task_types'], 0) + len(entry['scoring_questions']))
        nested_methods_cnt[nested_method] = (
            nested_methods_cnt.get(nested_method, 0) + len(entry['scoring_questions']))

        for i in entry['point_judges_rely']:
            if i == True:  # noqa: E712
                categories_acc[entry['category']] = (
                    categories_acc.get(entry['category'], 0) + 1)
                categories_avg_acc[category_avg] = (
                    categories_avg_acc.get(category_avg, 0) + 1)
                task_types_acc[entry['task_types']] = (
                    task_types_acc.get(entry['task_types'], 0) + 1)
                nested_methods_acc[nested_method] = (
                    nested_methods_acc.get(nested_method, 0) + 1)
                count_true += 1
            else:
                count_false += 1

    for t in constraint_types_and_composition_types_cnt.keys():
        constraint_types_and_composition_types_acc[t] = (
            constraint_types_and_composition_types_acc.get(t, 0)
            / constraint_types_and_composition_types_cnt[t])

    for t in categories_cnt.keys():
        categories_acc[t] = categories_acc.get(t, 0) / categories_cnt[t]

    for t in categories_avg_cnt.keys():
        categories_avg_acc[t] = categories_avg_acc.get(t, 0) / categories_avg_cnt[t]

    for t in nested_methods_cnt.keys():
        nested_methods_acc[t] = (
            nested_methods_acc.get(t, 0) / nested_methods_cnt[t])

    categories_acc = {k: categories_acc[k] for k in sorted(categories_acc)}
    categories_avg_acc = {k: categories_avg_acc[k] for k in sorted(categories_avg_acc)}
    nested_methods_acc = {k: nested_methods_acc[k] for k in sorted(nested_methods_acc)}

    for t in each_cnt.keys():
        each_acc[t] = each_acc.get(t, 0) / each_cnt[t]

    for t in task_types_cnt.keys():
        task_types_acc[t] = task_types_acc.get(t, 0) / task_types_cnt[t]

    # Coherent Test
    data_by_id = {}
    tree_1 = []
    tree_2 = []

    for entry in _data:
        data_by_id[entry['group']] = data_by_id.get(entry['group'], [])
        data_by_id[entry['group']].append(entry)

    for k in data_by_id.keys():
        depth = _get_selection_depth(data_by_id[k][0])
        if depth == 1:
            tree_1.append(data_by_id[k])
        elif depth >= 2:
            tree_2.append(data_by_id[k])

    tree_1_acc = 0
    tree_2_acc = 0

    total_1_acc = 0
    total_2_acc = 0

    total_1_cnt = 0
    total_2_cnt = 0

    for t in tree_1:
        flag = True
        for sample in t:
            total_1_cnt += 1
            fg = True
            for q in sample['point_judges_rely']:
                if q == False:  # noqa: E712
                    flag = False
                    fg = False
            if fg == True:  # noqa: E712
                total_1_acc += 1
        if flag == True:  # noqa: E712
            tree_1_acc += 1

    for t in tree_2:
        flag = True
        for sample in t:
            total_2_cnt += 1
            fg = True
            for q in sample['point_judges_rely']:
                if q == False:  # noqa: E712
                    flag = False
                    fg = False
            if fg == True:  # noqa: E712
                total_2_acc += 1
        if flag == True:  # noqa: E712
            tree_2_acc += 1

    # Handle zero-division for relative_drop (source_erratum)
    if total_1_cnt > 0 and total_1_acc > 0:
        single_relative_drop = ((total_1_acc / total_1_cnt - tree_1_acc / len(tree_1))
                                / (total_1_acc / total_1_cnt))
    else:
        single_relative_drop = 0.0

    if total_2_cnt > 0 and total_2_acc > 0:
        miltiple_relative_drop = ((total_2_acc / total_2_cnt - tree_2_acc / len(tree_2))
                                  / (total_2_acc / total_2_cnt))
    else:
        miltiple_relative_drop = 0.0

    return {
        "overall_drfr": count_true / (count_true + count_false),
        "categorized_drfr": categories_acc,
        "categorized_avg_drfr": categories_avg_acc,
        "task_types_drfr": task_types_acc,
        "nested_methods_drfr": nested_methods_acc,
        "constraint_types_and_composition_types_acc":
            constraint_types_and_composition_types_acc,
        "each_constraint_dimensions_and_composition_types_acc": each_acc,
        "single_origin_test": total_1_acc / total_1_cnt if total_1_cnt > 0 else 0.0,
        "single_coherent_test": tree_1_acc / len(tree_1) if len(tree_1) > 0 else 0.0,
        "single_relative_drop": single_relative_drop,
        "multiple_origin_test": total_2_acc / total_2_cnt if total_2_cnt > 0 else 0.0,
        "multiple_coherent_test": tree_2_acc / len(tree_2) if len(tree_2) > 0 else 0.0,
        "miltiple_relative_drop": miltiple_relative_drop,
    }


@ICL_EVALUATORS.register_module()
class ComplexBenchEvaluator(BaseEvaluator):
    """Evaluator for ComplexBench.

    Implements the full RAL (Rule-Augmented LLM-based) evaluation pipeline:
    1. For rule-based scoring questions: LLM extraction + deterministic rule evaluation
    2. For non-rule scoring questions: LLM-based evaluation
    3. Dependency-aware aggregation with DRFR and stratified metrics
    """

    def __init__(
        self,
        judge_cfg: Optional[ConfigDict] = None,
        pred_postprocessor: Optional[ConfigDict] = None,
        keep_predictions: bool = False,
    ) -> None:
        super().__init__(pred_postprocessor=pred_postprocessor)
        self.judge_cfg = judge_cfg
        self.judge_model = None
        self._keep_predictions = keep_predictions

    def _build_judge_model(self):
        """Build the judge model from config, or use pre-injected model."""
        if self.judge_model is not None:
            return
        if self.judge_cfg is None:
            raise ValueError(
                'judge_cfg is required for ComplexBenchEvaluator')
        model_cfg = deepcopy(self.judge_cfg)
        self.judge_model = build_model_from_cfg(model_cfg)

    def _call_judge_extraction(self, instruction, response, question, rule):
        """Call the judge model for extraction (rule-based questions)."""
        from .evaluation.prompts.RAL_extractor import (
            EXTRACTION_PROMPT,
            EXTRACTION_PROMPT_EACH,
        )

        instruction_truncated = instruction[:6000]
        output_truncated = (response[:4000] if response is not None
                            else "None")

        if 'each' in rule:
            content = EXTRACTION_PROMPT_EACH.format(
                instruction=instruction_truncated,
                response=output_truncated,
                question=question,
            )
        else:
            content = EXTRACTION_PROMPT.format(
                instruction=instruction_truncated,
                response=output_truncated,
                question=question,
            )

        messages = [{'role': 'user', 'content': content}]
        result = self.judge_model.generate([messages], max_out_len=8192)
        return result[0] if result else ''

    def _call_judge_evaluation(self, instruction, response, question):
        """Call the judge model for evaluation (non-rule questions)."""
        from .evaluation.prompts.RAL_evaluator import EVALUATION_PROMPT

        instruction_truncated = instruction[:6000]
        output_truncated = (response[:4000] if response is not None
                            else "None")

        content = EVALUATION_PROMPT.format(
            input=instruction_truncated,
            output=output_truncated,
            question=question,
        )

        messages = [{'role': 'user', 'content': content}]
        result = self.judge_model.generate([messages], max_out_len=8192)
        return result[0] if result else ''

    def _parse_evaluation_result(self, generation):
        """Parse the judge model's evaluation response."""
        re_result = re.findall(r'答案：是|答案：否', generation)
        if len(re_result) == 1:
            return '是' in re_result[0]
        else:
            if '是' in generation and '否' not in generation:
                return True
            else:
                return False

    def _preprocess_extraction(self, s, ass):
        """Preprocess extraction result to get segments."""
        if ass is None or s is None:
            return None, []
        if '【模型回复中评分问题的评测对象】\n' in ass:
            ass = ass.rsplit('【模型回复中评分问题的评测对象】\n', maxsplit=1)[1]
        ass = ass.rsplit('\n\n请注意', maxsplit=1)[0]
        ass = ass.rsplit('\n\n**注意', maxsplit=1)[0]
        ass = ass.rsplit('\n\n注意', maxsplit=1)[0]
        if '评分对象：' in ass:
            decompose = ass.rsplit('评分对象：', maxsplit=1)[1]
        elif '评测对象：' in ass:
            decompose = ass.rsplit('评测对象：', maxsplit=1)[1]
        elif '：' in ass:
            decompose = ass.rsplit('：', maxsplit=1)[1]
        else:
            decompose = ass

        if decompose.startswith('all'):
            rs = [s]
        elif 'None' in decompose:
            rs = []
        else:
            rs = decompose.split('||')
            rs = [r.strip() for r in rs]
        return decompose, rs

    def _rule_evaluate(self, rule_str, rs):
        """Apply deterministic rule evaluation."""
        from .evaluation.con_rule import decompose_judge
        return decompose_judge(rule_str, rs)

    def score(self, predictions, references=None, test_set=None):
        """Score predictions against the ComplexBench dataset.

        Args:
            predictions: List of model response strings (one per instruction).
            references: Not used (dataset entries are in test_set).
            test_set: The dataset containing instruction entries with
                scoring_questions.

        Returns:
            Dict with DRFR, stratified metrics, and details.
        """
        if test_set is None:
            raise ValueError('test_set is required for ComplexBenchEvaluator')

        self._build_judge_model()

        # Build the evaluation data
        data = []
        for row in test_set:
            data.append({
                'main_id': row['main_id'],
                'group': row['group'],
                'idx_in_group': row['idx_in_group'],
                'instruction': row['instruction'],
                'instruction_en': row['instruction_en'],
                'task_types': row['task_types'],
                'constraint_dimensions': row['constraint_dimensions'],
                'composition_types': row['composition_types'],
                'category': row['category'],
                'scoring_questions': row['scoring_questions'],
            })

        # Process each instruction
        point_judges = {}
        point_explanations = {}
        outputs = {}

        total_questions = sum(len(d['scoring_questions']) for d in data)
        progress = 0

        for i, (d, pred) in enumerate(zip(data, predictions)):
            main_id = d['main_id']
            outputs[main_id] = pred
            response = pred

            for j, q in enumerate(d['scoring_questions']):
                progress += 1
                if progress % 10 == 0:
                    logger.info(
                        f'ComplexBench evaluation progress: '
                        f'{progress}/{total_questions}')

                if q['rule'] is not None:
                    # Rule-based: extract then apply rule
                    extraction = self._call_judge_extraction(
                        d['instruction'], response,
                        q['question'], q['rule'])
                    decompose, rs = self._preprocess_extraction(
                        response, extraction)
                    result = self._rule_evaluate(q['rule'], rs)
                    # Normalize rule result (0/1/True/False/2)
                    if result == 0:
                        result = False
                    if result == 1:
                        result = True
                    if result == 2:
                        result = False
                    point_judges[(main_id, j)] = result
                    point_explanations[(main_id, j)] = 'RAL'
                else:
                    # LLM-based evaluation
                    evaluation = self._call_judge_evaluation(
                        d['instruction'], response,
                        q['question'])
                    point_judge = self._parse_evaluation_result(evaluation)
                    point_judges[(main_id, j)] = point_judge
                    point_explanations[(main_id, j)] = evaluation

        # Apply dependency cascading and build entries for aggregation
        outs = []
        for d in data:
            d['output'] = outputs[d['main_id']]
            d['point_judges'] = []
            d['point_explanations'] = []

            for i in range(len(d['scoring_questions'])):
                d['point_judges'].append(
                    point_judges[(d['main_id'], i)])
                d['point_explanations'].append(
                    point_explanations[(d['main_id'], i)])

            d = _get_rely_judgment(d)
            outs.append(d)

        # Aggregate
        agg_results = _aggregation(outs)

        # Build details
        details = []
        for d in outs:
            detail = {
                'main_id': d['main_id'],
                'group': d['group'],
                'prediction': d['output'],
                'point_judges': d['point_judges'],
                'point_judges_rely': d['point_judges_rely'],
                'point_explanations': d['point_explanations'],
            }
            details.append(detail)

        # Build flat results
        results = {
            'overall_drfr': agg_results['overall_drfr'],
            'details': details,
        }

        # Add all stratified metrics
        for key, val in agg_results.items():
            if key != 'overall_drfr':
                if isinstance(val, dict):
                    for sub_key, sub_val in val.items():
                        results[f'{key}_{sub_key}'] = sub_val
                else:
                    results[key] = val

        return results
