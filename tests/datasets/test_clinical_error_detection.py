import os
import tempfile
import json
import csv
from unittest.mock import patch, MagicMock

import pytest

try:
    from opencompass.datasets.clinical_error_detection import (
        ClinicalErrorDetectionDataset,
        ClinicalErrorDetectionEvaluator,
        parse_error_verdict,
        compute_pointwise_metrics,
        compute_bcr,
        build_pairs_jaccard,
        build_pairs_consecutive,
        build_pairs_for_dataset,
        PROMPTS,
        MEDERRBENCH_EN_PROMPTS,
        MEDERRBENCH_CN_PROMPTS,
        MEDRECT_JA_PROMPTS,
        CSV_PROMPT_MAP,
        DATASET_PROMPT_KEY,
    )
    HAS_OPENCOMPASS = True
except ImportError as e:
    HAS_OPENCOMPASS = False
    IMPORT_ERROR = str(e)


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestParseErrorVerdict:
    """Tests for error verdict parsing from model output."""

    def test_yes_verdict(self):
        text = "Evidence: wrong diagnosis\nAnalysis: The text says...\nConfidence: 85\nError: Yes"
        assert parse_error_verdict(text) == 1

    def test_no_verdict(self):
        text = "Evidence: NA\nAnalysis: No errors found\nConfidence: 90\nError: No"
        assert parse_error_verdict(text) == 0

    def test_case_insensitive(self):
        text = "Error: yes"
        assert parse_error_verdict(text) == 1

    def test_last_match_used(self):
        text = "Error: No\nError: Yes"
        assert parse_error_verdict(text) == 1

    def test_fallback_yes_no(self):
        assert parse_error_verdict("Yes") == 1
        assert parse_error_verdict("No") == 0

    def test_parse_failure(self):
        assert parse_error_verdict("unrelated text") == -1
        assert parse_error_verdict("") == -1
        assert parse_error_verdict(None) == -1


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestPointwiseMetrics:
    """Tests for pointwise metric computation."""

    def test_perfect_prediction(self):
        golds = [1, 0, 1, 0, 1, 0]
        preds = [1, 0, 1, 0, 1, 0]
        metrics = compute_pointwise_metrics(golds, preds)
        assert metrics['accuracy'] == 1.0
        assert metrics['balanced_accuracy'] == 1.0
        assert metrics['f1'] == 1.0
        assert metrics['n_parse_fail'] == 0

    def test_all_wrong(self):
        golds = [1, 0, 1, 0]
        preds = [0, 1, 0, 1]
        metrics = compute_pointwise_metrics(golds, preds)
        assert metrics['accuracy'] == 0.0
        assert metrics['balanced_accuracy'] == 0.0

    def test_parse_failures(self):
        golds = [1, 0, 1, 0]
        preds = [1, -1, -1, 0]
        metrics = compute_pointwise_metrics(golds, preds)
        assert metrics['n_parse_fail'] == 2
        assert metrics['n_valid'] == 2
        assert metrics['accuracy'] == 1.0

    def test_all_parse_failures(self):
        golds = [1, 0, 1, 0]
        preds = [-1, -1, -1, -1]
        metrics = compute_pointwise_metrics(golds, preds)
        assert 'error' in metrics

    def test_expected_fields(self):
        golds = [1, 0, 1, 0, 1, 0]
        preds = [1, 0, 1, 1, 0, 0]
        metrics = compute_pointwise_metrics(golds, preds)
        expected_keys = {
            'n_total', 'n_valid', 'n_parse_fail', 'accuracy',
            'balanced_accuracy', 'f1', 'precision', 'recall_sensitivity',
            'specificity', 'mcc', 'tp', 'fp', 'tn', 'fn'
        }
        assert expected_keys <= set(metrics.keys())


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestBCR:
    """Tests for Both-Correct Rate computation."""

    def test_all_both_correct(self):
        pairs = [
            {'error_id': 'e1', 'clean_id': 'c1'},
            {'error_id': 'e2', 'clean_id': 'c2'},
        ]
        preds_map = {'e1': 1, 'c1': 0, 'e2': 1, 'c2': 0}
        result = compute_bcr(pairs, preds_map)
        assert result['bcr'] == 100.0
        assert result['bcr_both_correct'] == 2

    def test_none_both_correct(self):
        pairs = [
            {'error_id': 'e1', 'clean_id': 'c1'},
        ]
        preds_map = {'e1': 0, 'c1': 0}
        result = compute_bcr(pairs, preds_map)
        assert result['bcr'] == 0.0

    def test_partial_both_correct(self):
        pairs = [
            {'error_id': 'e1', 'clean_id': 'c1'},
            {'error_id': 'e2', 'clean_id': 'c2'},
        ]
        preds_map = {'e1': 1, 'c1': 0, 'e2': 0, 'c2': 1}
        result = compute_bcr(pairs, preds_map)
        assert result['bcr'] == 50.0
        assert result['bcr_both_correct'] == 1

    def test_skip_parse_failures(self):
        pairs = [
            {'error_id': 'e1', 'clean_id': 'c1'},
            {'error_id': 'e2', 'clean_id': 'c2'},
        ]
        preds_map = {'e1': -1, 'c1': 0, 'e2': 1, 'c2': 0}
        result = compute_bcr(pairs, preds_map)
        assert result['bcr_skipped'] == 1
        assert result['bcr_total_pairs'] == 1


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestPairBuilding:
    """Tests for pair building functions."""

    def test_consecutive_pairs(self):
        rows = [
            {'Text ID': 'e1', 'Error Flag': 1, 'Text': 'err'},
            {'Text ID': 'c1', 'Error Flag': 0, 'Text': 'clean'},
            {'Text ID': 'e2', 'Error Flag': 1, 'Text': 'err2'},
            {'Text ID': 'c2', 'Error Flag': 0, 'Text': 'clean2'},
        ]
        pairs = build_pairs_consecutive(rows)
        assert len(pairs) == 2
        assert pairs[0] == {'error_id': 'e1', 'clean_id': 'c1'}
        assert pairs[1] == {'error_id': 'e2', 'clean_id': 'c2'}

    def test_consecutive_swapped(self):
        rows = [
            {'Text ID': 'c1', 'Error Flag': 0, 'Text': 'clean'},
            {'Text ID': 'e1', 'Error Flag': 1, 'Text': 'err'},
        ]
        pairs = build_pairs_consecutive(rows)
        assert pairs[0] == {'error_id': 'e1', 'clean_id': 'c1'}

    def test_jaccard_matching(self):
        rows = [
            {'Text ID': 'e1', 'Error Flag': 1, 'Text': 'patient has fever and cough'},
            {'Text ID': 'c1', 'Error Flag': 0, 'Text': 'patient has fever and cough'},
            {'Text ID': 'c2', 'Error Flag': 0, 'Text': 'completely different unrelated text'},
        ]
        pairs, orphans = build_pairs_jaccard(rows)
        assert len(pairs) == 1
        assert pairs[0]['error_id'] == 'e1'
        assert pairs[0]['clean_id'] == 'c1'


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestPromptRegistry:
    """Tests for prompt registry structure."""

    def test_prompts_have_neutral_and_conservative(self):
        for registry in [PROMPTS, MEDERRBENCH_EN_PROMPTS,
                         MEDERRBENCH_CN_PROMPTS, MEDRECT_JA_PROMPTS]:
            assert 'neutral' in registry
            assert 'conservative' in registry
            assert 'system' in registry['neutral']
            assert 'user' in registry['neutral']

    def test_prompt_templates_contain_medical_note_placeholder(self):
        for registry in [PROMPTS, MEDERRBENCH_EN_PROMPTS,
                         MEDERRBENCH_CN_PROMPTS, MEDRECT_JA_PROMPTS]:
            assert '{medical_note}' in registry['neutral']['user']

    def test_csv_prompt_map(self):
        assert 'MS-Test.csv' in CSV_PROMPT_MAP
        assert 'MS_Test.csv' in CSV_PROMPT_MAP
        assert 'MedErrBench-EN-Test.csv' in CSV_PROMPT_MAP
        assert 'MedErrBench-CN-Test.csv' in CSV_PROMPT_MAP
        assert 'MedRECT-JA-Test.csv' in CSV_PROMPT_MAP

    def test_dataset_prompt_key(self):
        assert DATASET_PROMPT_KEY['MS_Test'] == 'MS-Test.csv'
        assert DATASET_PROMPT_KEY['MedErrBench_EN_Test'] == 'MedErrBench-EN-Test.csv'
        assert DATASET_PROMPT_KEY['MedErrBench_CN_Test'] == 'MedErrBench-CN-Test.csv'
        assert DATASET_PROMPT_KEY['MedRECT_JA_Test'] == 'MedRECT-JA-Test.csv'


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestClinicalErrorDetectionDataset:
    """Tests for dataset loading."""

    def _make_csv(self, path, rows):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'Text ID', 'Text', 'Sentences', 'Error Flag',
                'Error Type', 'Error Sentence ID', 'Error Sentence',
                'Corrected Sentence', 'Corrected Text'
            ])
            writer.writeheader()
            writer.writerows(rows)

    def test_load_basic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, 'MS-Test.csv')
            self._make_csv(csv_path, [
                {
                    'Text ID': 'ms-test-0',
                    'Text': 'Patient has fever.',
                    'Sentences': '0 Patient has fever.',
                    'Error Flag': 1,
                    'Error Type': 'diagnosis',
                    'Error Sentence ID': '0',
                    'Error Sentence': 'Patient has fever.',
                    'Corrected Sentence': 'Patient has cough.',
                    'Corrected Text': 'Patient has cough.',
                },
                {
                    'Text ID': 'ms-test-1',
                    'Text': 'Patient is healthy.',
                    'Sentences': '0 Patient is healthy.',
                    'Error Flag': 0,
                    'Error Type': 'NA',
                    'Error Sentence ID': '-1',
                    'Error Sentence': 'NA',
                    'Corrected Sentence': 'NA',
                    'Corrected Text': 'NA',
                },
            ])

            dataset = ClinicalErrorDetectionDataset.load(
                csv_path, dataset_id='MS_Test', prompt_version='neutral'
            )

            assert len(dataset) == 2
            assert dataset[0]['text_id'] == 'ms-test-0'
            assert dataset[0]['gold'] == 1
            assert dataset[0]['dataset_id'] == 'MS_Test'
            assert 'system_prompt' in dataset[0]
            assert 'user_prompt' in dataset[0]
            assert '{medical_note}' not in dataset[0]['user_prompt']

    def test_prompt_version_conservative(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, 'MS-Test.csv')
            self._make_csv(csv_path, [
                {
                    'Text ID': 'ms-test-0',
                    'Text': 'Patient has fever.',
                    'Sentences': '0 Patient has fever.',
                    'Error Flag': 1,
                    'Error Type': 'diagnosis',
                    'Error Sentence ID': '0',
                    'Error Sentence': 'Patient has fever.',
                    'Corrected Sentence': 'Patient has cough.',
                    'Corrected Text': 'Patient has cough.',
                },
            ])

            dataset = ClinicalErrorDetectionDataset.load(
                csv_path, dataset_id='MS_Test', prompt_version='conservative'
            )

            assert 'conservative' in dataset[0]['system_prompt'].lower()

    def test_mederrbench_en_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, 'MedErrBench-EN-Test.csv')
            self._make_csv(csv_path, [
                {
                    'Text ID': 'en-test-0',
                    'Text': 'Patient has fever.',
                    'Sentences': '0 Patient has fever.',
                    'Error Flag': 1,
                    'Error Type': 'Management',
                    'Error Sentence ID': '0',
                    'Error Sentence': 'Patient has fever.',
                    'Corrected Sentence': 'Patient has cough.',
                    'Corrected Text': 'Patient has cough.',
                },
            ])

            dataset = ClinicalErrorDetectionDataset.load(
                csv_path, dataset_id='MedErrBench_EN_Test',
                prompt_version='neutral'
            )

            assert 'pharmacotherapy' in dataset[0]['user_prompt']

    def test_pairs_included(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, 'MS-Test.csv')
            self._make_csv(csv_path, [
                {
                    'Text ID': 'ms-test-0',
                    'Text': 'Patient has fever and cough.',
                    'Sentences': '0 Patient has fever and cough.',
                    'Error Flag': 1,
                    'Error Type': 'diagnosis',
                    'Error Sentence ID': '0',
                    'Error Sentence': 'Patient has fever.',
                    'Corrected Sentence': 'Patient has cough.',
                    'Corrected Text': 'Patient has cough.',
                },
                {
                    'Text ID': 'ms-test-1',
                    'Text': 'Patient has fever and cough.',
                    'Sentences': '0 Patient has fever and cough.',
                    'Error Flag': 0,
                    'Error Type': 'NA',
                    'Error Sentence ID': '-1',
                    'Error Sentence': 'NA',
                    'Corrected Sentence': 'NA',
                    'Corrected Text': 'NA',
                },
            ])

            dataset = ClinicalErrorDetectionDataset.load(
                csv_path, dataset_id='MS_Test', prompt_version='neutral'
            )

            pairs = dataset[0]['pairs']
            assert len(pairs) == 1
            assert pairs[0]['error_id'] == 'ms-test-0'
            assert pairs[0]['clean_id'] == 'ms-test-1'


@pytest.mark.skipif(not HAS_OPENCOMPASS,
                    reason='opencompass dependencies not installed')
class TestClinicalErrorDetectionEvaluator:
    """Tests for the evaluator."""

    def test_score_basic(self):
        evaluator = ClinicalErrorDetectionEvaluator(dataset_id='MS_Test')
        predictions = [
            "Evidence: NA\nAnalysis: ...\nConfidence: 90\nError: Yes",
            "Evidence: NA\nAnalysis: ...\nConfidence: 90\nError: No",
            "Error: Yes",
            "Error: No",
        ]
        references = [1, 0, 1, 0]
        result = evaluator.score(predictions, references)

        assert 'accuracy' in result
        assert result['accuracy'] == 1.0
        assert 'balanced_accuracy' in result
        assert 'details' in result
        assert len(result['details']) == 4

    def test_score_with_pairs_in_test_set(self):
        evaluator = ClinicalErrorDetectionEvaluator(dataset_id='MS_Test')
        predictions = [
            "Error: Yes",
            "Error: No",
        ]
        references = [1, 0]
        test_set = [
            {'text_id': 'e1', 'pairs': [{'error_id': 'e1', 'clean_id': 'c1'}]},
            {'text_id': 'c1', 'pairs': [{'error_id': 'e1', 'clean_id': 'c1'}]},
        ]
        result = evaluator.score(predictions, references, test_set=test_set)

        assert 'bcr' in result
        assert result['bcr'] == 100.0

    def test_score_length_mismatch(self):
        evaluator = ClinicalErrorDetectionEvaluator(dataset_id='MS_Test')
        result = evaluator.score(["Error: Yes"], [1, 0])
        assert 'error' in result

    def test_score_parse_failure(self):
        evaluator = ClinicalErrorDetectionEvaluator(dataset_id='MS_Test')
        predictions = ["unrelated", "unrelated"]
        references = [1, 0]
        result = evaluator.score(predictions, references)
        assert 'error' in result
        assert result['error'] == 'No valid predictions'

    def test_score_all_metrics_present(self):
        evaluator = ClinicalErrorDetectionEvaluator(dataset_id='MS_Test')
        predictions = [
            "Error: Yes", "Error: No", "Error: Yes", "Error: No",
            "Error: Yes", "Error: No",
        ]
        references = [1, 0, 0, 1, 1, 0]
        result = evaluator.score(predictions, references)

        expected = {
            'n_total', 'n_valid', 'n_parse_fail', 'accuracy',
            'balanced_accuracy', 'f1', 'precision', 'recall_sensitivity',
            'specificity', 'mcc', 'tp', 'fp', 'tn', 'fn', 'details'
        }
        assert expected <= set(result.keys())
