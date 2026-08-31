"""Permanent integration tests for the IOL-AI benchmark dataset and evaluator."""
import json
import os
import sys

import pytest

# Ensure target is in path
_project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


class TestIOLAIDataset:
    """Tests for IOLAIDataset loader."""

    def test_load_returns_dataset(self):
        """Test that load() returns a Dataset with expected columns."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        dataset = IOLAIDataset.load(data_path)

        from datasets import Dataset
        assert isinstance(dataset, Dataset)

        expected_cols = {
            'id', 'context', 'query', 'work_lang', 'task_lang',
            'task_type', 'eval_type', 'answer', 'split', 'points', 'n_items',
        }
        assert set(dataset.column_names) == expected_cols
        assert len(dataset) == 14

    def test_all_ids_present(self):
        """Test that all 14 expected row IDs are present."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        dataset = IOLAIDataset.load(data_path)

        expected_ids = [
            '12026010100', '12026010200', '12026020100', '12026020200',
            '12026020300', '12026020400', '12026020500', '12026030100',
            '12026030200', '12026040100', '12026040200', '12026040300',
            '12026050100', '12026050200',
        ]
        actual_ids = [r['id'] for r in dataset]
        assert actual_ids == expected_ids

    def test_split_counts(self):
        """Test that public and private split counts are correct."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        dataset = IOLAIDataset.load(data_path)

        public = [r for r in dataset if r['split'] == 'public']
        private = [r for r in dataset if r['split'] == 'private']
        assert len(public) == 8
        assert len(private) == 6

    def test_answer_is_valid_json(self):
        """Test that answer fields are valid JSON lists."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        dataset = IOLAIDataset.load(data_path)

        for row in dataset:
            ans = json.loads(row['answer'])
            assert isinstance(ans, list)
            assert len(ans) > 0

    def test_n_items_matches_answer_length(self):
        """Test that n_items equals the length of the answer list."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        dataset = IOLAIDataset.load(data_path)

        for row in dataset:
            ans = json.loads(row['answer'])
            assert row['n_items'] == len(ans)

    def test_points_zero_row(self):
        """Test that the row with 0 points (id=12026020400) is correctly loaded."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        dataset = IOLAIDataset.load(data_path)

        zero_pt = [r for r in dataset if r['id'] == '12026020400']
        assert len(zero_pt) == 1
        assert zero_pt[0]['points'] == 0.0


class TestIOLAIEvaluator:
    """Tests for IOLAIEvaluator scoring."""

    def _load_dataset(self):
        from opencompass.datasets.iol_ai.iol_ai import IOLAIDataset
        data_path = os.path.join(_project_root, 'data', 'iol_ai')
        return IOLAIDataset.load(data_path)

    def test_perfect_score(self):
        """Test that perfect predictions yield score 1.0."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIEvaluator
        dataset = self._load_dataset()

        # Create perfect predictions by using the gold answers
        perfect_preds = []
        for row in dataset:
            gold = json.loads(row['answer'])
            if row['eval_type'] == 'multi':
                # For multi, take the first alternative of each item
                items = [g[0] if isinstance(g, list) else g for g in gold]
            else:
                items = gold
            perfect_preds.append('\n'.join(items))

        evaluator = IOLAIEvaluator()
        references = [{
            'id': r['id'],
            'answer': r['answer'],
            'eval_type': r['eval_type'],
            'points': r['points'],
        } for r in dataset]

        result = evaluator.score(perfect_preds, references)
        assert result['score'] == pytest.approx(1.0, abs=0.01)
        assert result['exact_match'] == pytest.approx(1.0, abs=0.01)
        assert result['chrf'] == pytest.approx(1.0, abs=0.01)

    def test_empty_prediction(self):
        """Test that empty predictions produce score 0.0."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIEvaluator
        dataset = self._load_dataset()

        empty_preds = [''] * len(dataset)
        evaluator = IOLAIEvaluator()
        references = [{
            'id': r['id'],
            'answer': r['answer'],
            'eval_type': r['eval_type'],
            'points': r['points'],
        } for r in dataset]

        result = evaluator.score(empty_preds, references)
        assert result['score'] == 0.0
        assert result['exact_match'] == 0.0
        assert result['chrf'] == 0.0

    def test_length_mismatch(self):
        """Test that mismatched lengths return an error."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIEvaluator
        dataset = self._load_dataset()

        evaluator = IOLAIEvaluator()
        references = [{'id': 'x', 'answer': '["a"]', 'eval_type': 'single', 'points': 1.0}]
        result = evaluator.score(['test'], references * 2)
        assert 'error' in result

    def test_json_list_prediction(self):
        """Test that JSON list predictions are correctly parsed."""
        from opencompass.datasets.iol_ai.iol_ai import IOLAIEvaluator
        dataset = self._load_dataset()

        # Use the first row which has 5 items
        row = dataset[0]
        assert row['n_items'] == 5
        gold = json.loads(row['answer'])

        evaluator = IOLAIEvaluator()
        references = [{
            'id': row['id'],
            'answer': row['answer'],
            'eval_type': row['eval_type'],
            'points': row['points'],
        }]

        # Perfect JSON list prediction
        result = evaluator.score([json.dumps(gold)], references)
        assert result['exact_match'] == pytest.approx(1.0, abs=0.01)

    def test_parse_pred_items_truncation(self):
        """Test that parse_pred_items truncates long predictions."""
        from opencompass.datasets.iol_ai import metric
        result = metric.parse_pred_items('a\nb\nc\nd\ne\nf', 3)
        assert len(result) == 3
        assert result == ['a', 'b', 'c']

    def test_parse_pred_items_padding(self):
        """Test that parse_pred_items pads short predictions."""
        from opencompass.datasets.iol_ai import metric
        result = metric.parse_pred_items('a\nb', 5)
        assert len(result) == 5
        assert result[0] == 'a'
        assert result[1] == 'b'
        assert result[2] == ''

    def test_parse_pred_items_numbered(self):
        """Test that parse_pred_items strips numbering."""
        from opencompass.datasets.iol_ai import metric
        result = metric.parse_pred_items('1. alpha\n2) beta\n3. gamma', 3)
        assert result == ['alpha', 'beta', 'gamma']

    def test_parse_pred_items_json(self):
        """Test that parse_pred_items handles JSON input."""
        from opencompass.datasets.iol_ai import metric
        result = metric.parse_pred_items('["alpha", "beta", "gamma"]', 3)
        assert result == ['alpha', 'beta', 'gamma']

    def test_aggregate_returns_expected_keys(self):
        """Test that aggregate returns score, chrf, exact_match."""
        from opencompass.datasets.iol_ai import metric
        rows = [
            {'em': 1.0, 'cf': 0.9, 'points': 1.0},
            {'em': 0.0, 'cf': 0.5, 'points': 1.0},
        ]
        agg = metric.aggregate(rows)
        assert 'score' in agg
        assert 'chrf' in agg
        assert 'exact_match' in agg
        assert 0.0 <= agg['score'] <= 1.0
        assert 0.0 <= agg['chrf'] <= 1.0
        assert 0.0 <= agg['exact_match'] <= 1.0

    def test_aggregate_zero_points_row_excluded(self):
        """Test that a row with 0 points does not affect the weighted mean."""
        from opencompass.datasets.iol_ai import metric
        rows = [
            {'em': 1.0, 'cf': 1.0, 'points': 1.0},
            {'em': 0.0, 'cf': 0.0, 'points': 0.0},
        ]
        agg = metric.aggregate(rows)
        assert agg['exact_match'] == 1.0
        assert agg['chrf'] == 1.0
        assert agg['score'] == 1.0

    def test_aggregate_all_zero_points(self):
        """Test that aggregate handles all-zero points gracefully."""
        from opencompass.datasets.iol_ai import metric
        rows = [
            {'em': 1.0, 'cf': 1.0, 'points': 0.0},
            {'em': 0.5, 'cf': 0.5, 'points': 0.0},
        ]
        agg = metric.aggregate(rows)
        assert agg['score'] == 0.0


class TestIOLAIConfig:
    """Tests for IOL-AI config loading."""

    def test_config_imports(self):
        """Test that the config module can be imported."""
        from mmengine.config import read_base
        with read_base():
            from opencompass.configs.datasets.iol_ai.iol_ai_gen_6ff468 import \
                iol_ai_datasets  # noqa: F401

        assert len(iol_ai_datasets) == 1
        cfg = iol_ai_datasets[0]
        assert cfg['abbr'] == 'iol_ai'
        assert cfg['type'].__name__ == 'IOLAIDataset'
        assert 'reader_cfg' in cfg
        assert cfg['reader_cfg']['input_columns'] == ['context', 'query']
        assert cfg['reader_cfg']['output_column'] == 'answer'
        assert 'infer_cfg' in cfg
        assert 'eval_cfg' in cfg
        assert cfg['eval_cfg']['evaluator']['type'].__name__ == 'IOLAIEvaluator'

    def test_dataset_construction(self):
        """Test that the dataset can be constructed from config."""
        from mmengine.config import read_base
        with read_base():
            from opencompass.configs.datasets.iol_ai.iol_ai_gen_6ff468 import \
                iol_ai_datasets  # noqa: F401

        cfg = iol_ai_datasets[0]
        from opencompass.registry import build_from_cfg
        # Build a minimal config - path must point to data
        import copy
        test_cfg = copy.deepcopy(cfg)
        test_cfg['path'] = os.path.join(_project_root, 'data', 'iol_ai')
        test_cfg.pop('abbr', None)
        # Just test that the load static method works
        dataset = cfg['type'].load(test_cfg['path'])
        assert len(dataset) == 14
