import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mmengine.config import Config

from opencompass.datasets import (
    CLINICAL_ERROR_DETECTION_REVISION,
    PROMPTS,
    ClinicalErrorDetectionDataset,
    ClinicalErrorDetectionEvaluator,
    ensure_clinical_error_detection_data,
    parse_error_verdict,
)


FIELDS = [
    'Text ID', 'Text', 'Sentences', 'Error Flag', 'Error Type',
    'Error Sentence ID', 'Error Sentence', 'Corrected Sentence',
    'Corrected Text',
]


def _empty_row():
    return {field: '' for field in FIELDS}


def _write_csv(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class TestClinicalErrorDetection(unittest.TestCase):

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.data_root = Path(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)

        ms_rows = [
            _empty_row() | {
                'Text ID': 'ms-error',
                'Text': 'patient has fever and chest pain',
                'Error Flag': '1',
                'Error Type': 'diagnosis',
                'Error Sentence': 'patient has fever and chest pain',
                'Corrected Sentence': 'patient has fever and cough',
            },
            _empty_row() | {
                'Text ID': 'ms-clean',
                'Text': 'patient has fever and cough',
                'Error Flag': '0',
            },
            _empty_row() | {
                'Text ID': 'ms-error-2',
                'Text': 'patient has fever and chest pain',
                'Error Flag': '1',
                'Error Type': 'diagnosis',
                'Error Sentence': 'patient has fever and chest pain',
                'Corrected Sentence': 'patient has fever and cough',
            },
            _empty_row() | {
                'Text ID': 'ms-clean-2',
                'Text': 'patient has fever and cough',
                'Error Flag': '0',
            },
        ]
        _write_csv(self.data_root / 'MS-Test.csv', ms_rows)
        _write_csv(self.data_root / 'MedErrBench-EN-Test.csv', [
            {**row, 'Text ID': 'en-' + row['Text ID'].removeprefix('ms-')}
            for row in ms_rows
        ])
        _write_csv(self.data_root / 'MedErrBench-CN-Test.csv', [
            {**row, 'Text ID': 'cn-' + row['Text ID'].removeprefix('ms-')}
            for row in ms_rows
        ])
        _write_csv(self.data_root / 'MedRECT-JA-Test.csv', [
            {**row, 'Text ID': 'ja-' + row['Text ID'].removeprefix('ms-')}
            for row in ms_rows
        ])
        with open(self.data_root / 'MedRECT-JA-pairs.json', 'w',
                  encoding='utf-8') as handle:
            json.dump([{'error_id': 'ja-error', 'clean_id': 'ja-clean'}],
                      handle)

    def test_dataset_and_config_use_official_prompts(self):
        dataset = ClinicalErrorDetectionDataset(
            reader_cfg=dict(input_columns=['prompt'], output_column='label'),
            data_root=str(self.data_root),
            dataset_name='mederrbench_en',
            prompt_style='conservative',
        )
        row = dataset.test[0]
        expected_prompt = PROMPTS['mederrbench_en']['conservative']['user'].format(
            medical_note=row['medical_note'])
        self.assertEqual(row['prompt'], expected_prompt)
        self.assertEqual(row['label'], 1)

        config_path = Path(
            'opencompass/configs/datasets/clinical_error_detection/'
            'clinical_error_detection_gen.py')
        with mock.patch.dict(os.environ, {
                'CLINICAL_ERROR_DETECTION_DATA_DIR': str(self.data_root)}):
            config = Config.fromfile(str(config_path))
        self.assertEqual(len(config.clinical_error_detection_datasets), 4)
        entry = config.clinical_error_detection_datasets[1]
        messages = entry['infer_cfg']['prompt_template']['messages']
        self.assertEqual(messages[0]['content'], '{system_prompt}')
        self.assertEqual(messages[1]['content'], '{prompt}')
        constructed = entry['type'](
            reader_cfg=entry['reader_cfg'],
            data_root=entry['data_root'],
            dataset_name=entry['dataset_name'],
            prompt_style=entry['prompt_style'],
        )
        self.assertEqual(
            constructed.test[0]['system_prompt'],
            PROMPTS['mederrbench_en']['neutral']['system'])
        self.assertEqual(
            constructed.test[0]['prompt'],
            PROMPTS['mederrbench_en']['neutral']['user'].format(
                medical_note=constructed.test[0]['medical_note']))

    def test_data_acquisition_is_pinned_and_fails_clearly(self):
        self.assertEqual(
            CLINICAL_ERROR_DETECTION_REVISION,
            'd7eb086c324b473c43a9de86e0e653a25d729835')
        with tempfile.TemporaryDirectory() as empty_root:
            with self.assertRaisesRegex(FileNotFoundError, 'not found'):
                ensure_clinical_error_detection_data(
                    empty_root, download=False)

    def test_random_bcr_uses_pointwise_valid_denominator(self):
        evaluator = ClinicalErrorDetectionEvaluator(
            data_root=str(self.data_root), dataset_name='mederrbench_en')
        dataset = ClinicalErrorDetectionDataset(
            reader_cfg=dict(input_columns=['prompt'], output_column='label'),
            data_root=str(self.data_root),
            dataset_name='mederrbench_en',
        )
        result = evaluator.score(
            predictions=[
                'Evidence: "patient has fever and chest pain"\nError: Yes',
                'Evidence: "patient has fever and cough"\nError: Yes',
                'unparseable',
                'Evidence: "patient has fever and cough"\nError: No',
            ],
            references=dataset.test['label'],
            test_set=dataset.test,
        )
        self.assertEqual(result['n_valid'], 3)
        self.assertAlmostEqual(result['accuracy'], 0.6667)
        self.assertGreater(result['BCR_mean'], 20.0)
        self.assertLess(result['BCR_mean'], 45.0)

    def test_zero_eca_denominator_is_unscorable(self):
        evaluator = ClinicalErrorDetectionEvaluator(
            data_root=str(self.data_root), dataset_name='mederrbench_en')
        dataset = ClinicalErrorDetectionDataset(
            reader_cfg=dict(input_columns=['prompt'], output_column='label'),
            data_root=str(self.data_root),
            dataset_name='mederrbench_en',
        )
        result = evaluator.score(
            predictions=['Evidence: "none"\nError: No'] * len(dataset.test),
            references=dataset.test['label'],
            test_set=dataset.test,
        )
        self.assertEqual(result['ECA_error'], 'No valid ECA denominator')

    def test_evaluator_scores_parser_pair_and_eca(self):
        evaluator = ClinicalErrorDetectionEvaluator(
            data_root=str(self.data_root), dataset_name='mederrbench_en')
        dataset = ClinicalErrorDetectionDataset(
            reader_cfg=dict(input_columns=['prompt'], output_column='label'),
            data_root=str(self.data_root),
            dataset_name='mederrbench_en',
        )
        predictions = [
            'Evidence: "patient has fever and chest pain"\n'
            'Analysis: The diagnosis is unsupported.\n'
            'Confidence: 90\nError: Yes',
            'Evidence: "patient has fever and cough"\n'
            'Analysis: No error is supported.\n'
            'Confidence: 80\nError: Yes',
            'Evidence: "patient has fever and chest pain"\n'
            'Analysis: The diagnosis is unsupported.\n'
            'Confidence: 90\nError: Yes',
            'Evidence: "patient has fever and chest pain"\n'
            'Analysis: No error is supported.\n'
            'Confidence: 80\nError: [No]',
        ]
        result = evaluator.score(
            predictions=predictions,
            references=dataset.test['label'],
            test_set=dataset.test,
        )
        self.assertEqual(result['tp'], 2)
        self.assertEqual(result['tn'], 1)
        self.assertEqual(result['fp'], 1)
        self.assertEqual(result['accuracy'], 0.75)
        self.assertEqual(result['BCR'], 50.0)
        self.assertEqual(result['ECA']['Cat_A'], 1)
        self.assertEqual(result['pred1'], 0.75)

    def test_parse_and_unscorable_states(self):
        self.assertEqual(parse_error_verdict('Error: **Yes**'), 1)
        self.assertEqual(parse_error_verdict('Error: [No]'), 0)
        self.assertEqual(parse_error_verdict('Response:\nYes'), 1)
        self.assertEqual(parse_error_verdict('unparseable'), -1)

        evaluator = ClinicalErrorDetectionEvaluator(
            data_root=str(self.data_root), dataset_name='mederrbench_en')
        dataset = ClinicalErrorDetectionDataset(
            reader_cfg=dict(input_columns=['prompt'], output_column='label'),
            data_root=str(self.data_root),
            dataset_name='mederrbench_en',
        )
        with self.assertRaisesRegex(ValueError, 'No valid predictions'):
            evaluator.score(
                predictions=['unparseable'] * len(dataset.test),
                references=dataset.test['label'],
                test_set=dataset.test,
            )


if __name__ == '__main__':
    unittest.main()
