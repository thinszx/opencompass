import csv
import json
import os.path as osp

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import get_data_path

from ..base import BaseDataset
from . import metric


@LOAD_DATASET.register_module()
class IOLAIDataset(BaseDataset):

    @staticmethod
    def load(path: str, name: str = 'test'):
        path = get_data_path(path, local_mode=True)
        test_path = osp.join(path, 'test.csv')
        solution_path = osp.join(path, 'solution.csv')

        with open(test_path, encoding='utf-8') as f:
            test_rows = list(csv.DictReader(f))
        with open(solution_path, encoding='utf-8') as f:
            sol_rows = list(csv.DictReader(f))

        sol_by_id = {r['id']: r for r in sol_rows}

        data = []
        for row in test_rows:
            rid = row['id']
            sol = sol_by_id.get(rid)
            if sol is None:
                continue
            gold_list = json.loads(sol['answer'])
            data.append({
                'id': rid,
                'context': row['context'],
                'query': row['query'],
                'work_lang': row['work_lang'],
                'task_lang': row['task_lang'],
                'task_type': row['task_type'],
                'eval_type': row['eval_type'],
                'answer': sol['answer'],
                'split': sol['split'],
                'points': float(sol['points']) if sol['points'].strip() else 1.0,
                'n_items': len(gold_list),
            })

        return Dataset.from_list(data)


@ICL_EVALUATORS.register_module()
class IOLAIEvaluator(BaseEvaluator):

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {'error': 'predictions and references have different length'}

        rows = []
        details = {}
        for i, (pred, ref) in enumerate(zip(predictions, references)):
            gold_list = json.loads(ref['answer'])
            is_multi = ref.get('eval_type', 'single') == 'multi'
            pred_items = metric.parse_pred_items(pred, len(gold_list))

            em_scores, cf_scores = [], []
            for pred_item, gold_item in zip(pred_items, gold_list):
                alts = gold_item if is_multi else [gold_item]
                em, cf = metric.item_scores(pred_item, alts)
                em_scores.append(em)
                cf_scores.append(cf)

            n = len(em_scores)
            row_em = sum(em_scores) / n if n > 0 else 0.0
            row_cf = sum(cf_scores) / n if n > 0 else 0.0
            row_points = float(ref.get('points', 1.0))

            rows.append({'em': row_em, 'cf': row_cf, 'points': row_points})
            details[str(i)] = {
                'id': ref['id'],
                'pred': pred,
                'em': row_em,
                'cf': row_cf,
                'points': row_points,
            }

        agg = metric.aggregate(rows)
        agg['details'] = details
        return agg
