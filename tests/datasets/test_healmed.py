import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from mmengine.config import Config

from opencompass.datasets import HealMedAccuracyEvaluator, HealMedDataset, healmed_judge_postprocess
from opencompass.datasets.healmed_prompts import (HEALMED_JUDGE_SYSTEM_PROMPT,
                                                  HEALMED_JUDGE_USER_PROMPT,
                                                  HEALMED_PROMPTS,
                                                  HEALMED_SYSTEM_INSTRUCTION)
from opencompass.models.openai_api import OpenAISDK
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import (ICL_EVALUATORS, ICL_INFERENCERS,
                                  ICL_PROMPT_TEMPLATES, ICL_RETRIEVERS)
from opencompass.utils import build_dataset_from_cfg

TARGET_ROOT = Path(__file__).parents[2]
HEALMED_CONFIG = TARGET_ROOT / 'opencompass/configs/datasets/HealMed/healmed_gen.py'
HEALMED_SUMMARIZER = TARGET_ROOT / 'opencompass/configs/summarizers/healmed.py'
DATASET_INDEX = TARGET_ROOT / 'dataset-index.yml'

LANGUAGES = ('en', 'de', 'es', 'pt', 'ja', 'zh', 'th', 'sw', 'zu')
SOURCE_COUNTS = {
    ('MCQA', 'HeadQA'): 75,
    ('MCQA', 'MMLU-Pro'): 75,
    ('MCQA', 'MedExpQA'): 75,
    ('MCQA', 'MedQA'): 75,
    ('NLI', 'BioNLI'): 150,
    ('QA', 'ExpertQA-Bio'): 40,
    ('QA', 'ExpertQA-Med'): 160,
    ('QA', 'LiveQA'): 200,
}


class _DummyModel:
    is_api = False


def _write_fixture(path: Path, language: str) -> None:
    rows = []
    for (task, source), count in SOURCE_COUNTS.items():
        for index in range(count):
            rows.append({
                'id': f'{task.lower()}-{source.lower()}-{index:04d}',
                'input': f'{task} input {index}',
                'language': language,
                'source_dataset': source,
                'target': 'A' if task in {'MCQA', 'NLI'} else 'reference answer',
                'task': task,
            })
    with path.open('w', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')


class TestHealMedIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp_dir.name)
        cls.fixture_paths = {}
        for language in LANGUAGES:
            path = cls.root / f'healmed-{language}-test.jsonl'
            _write_fixture(path, language)
            cls.fixture_paths[language] = str(path)

        with patch.dict(os.environ, {
                'OC_JUDGE_MODEL': 'healmed-test-judge',
                'OC_JUDGE_API_BASE': 'http://test.invalid/v1/',
        }):
            cls.config = Config.fromfile(str(HEALMED_CONFIG))
        cls.summarizer = Config.fromfile(str(HEALMED_SUMMARIZER))

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_native_config_loads_all_declared_components(self):
        datasets = self.config['healmed_datasets']
        self.assertEqual(len(datasets), 72)
        abbreviations = [dataset['abbr'] for dataset in datasets]
        self.assertEqual(len(abbreviations), len(set(abbreviations)))

        for dataset_cfg in datasets:
            local_cfg = copy.deepcopy(dataset_cfg)
            local_cfg['path'] = self.fixture_paths[local_cfg['language']]
            dataset = build_dataset_from_cfg(local_cfg)
            expected_count = SOURCE_COUNTS[(local_cfg['task'], local_cfg['source_dataset'])]
            self.assertEqual(len(dataset.test), expected_count)
            self.assertEqual(dataset.test[0]['language'], local_cfg['language'])
            self.assertEqual(dataset.test[0]['question'], dataset.test[0]['input'])

            prompt = ICL_PROMPT_TEMPLATES.build(
                local_cfg['infer_cfg']['prompt_template'])
            formatted_prompt = prompt.generate_item(dataset.test[0])
            self.assertIn(dataset.test[0]['question'], str(formatted_prompt))
            self.assertNotIn('{question}', str(formatted_prompt))

            retriever = ICL_RETRIEVERS.build(
                dict(type=ZeroRetriever, dataset=dataset))
            self.assertEqual(len(retriever.retrieve()), expected_count)

            inferencer_cfg = copy.deepcopy(local_cfg['infer_cfg']['inferencer'])
            inferencer_cfg['output_json_filepath'] = self.temp_dir.name
            inferencer = ICL_INFERENCERS.build(
                inferencer_cfg, default_args={'model': _DummyModel()})
            expected_max_out_len = 32 if local_cfg['task'] in {'MCQA', 'NLI'} else 2048
            self.assertEqual(inferencer.max_out_len, expected_max_out_len)

            evaluator = ICL_EVALUATORS.build(local_cfg['eval_cfg']['evaluator'])
            if local_cfg['task'] == 'QA':
                self.assertIsInstance(evaluator.prompt_template, object)
            else:
                self.assertIsInstance(evaluator, HealMedAccuracyEvaluator)

    def test_prompt_protocol_is_preserved(self):
        self.assertEqual(HEALMED_SYSTEM_INSTRUCTION, 'You are a medical expert.')
        self.assertEqual(HEALMED_JUDGE_SYSTEM_PROMPT,
                         'You are a careful medical answer evaluator. Return only valid JSON.')
        for task in ('MCQA', 'NLI', 'QA'):
            self.assertEqual(set(HEALMED_PROMPTS[task]), set(LANGUAGES))
            for language in LANGUAGES:
                self.assertEqual(HEALMED_PROMPTS[task][language].count('{question}'), 1)
        for placeholder in ('{target_language}', '{expert_verified_question}',
                            '{expert_verified_answer}', '{model_answer}'):
            self.assertEqual(HEALMED_JUDGE_USER_PROMPT.count(placeholder), 1)

    def test_summarizer_groups_match_paper_protocol(self):
        groups = {
            group['name']: group['subsets']
            for group in self.summarizer['healmed_summary_groups']
        }
        self.assertEqual(
            set(groups['healmed_qa_higher_resource']),
            {f'healmed_qa_{language}' for language in ('en', 'de', 'es', 'pt', 'ja', 'zh')})
        self.assertEqual(
            set(groups['healmed_qa_lower_resource']),
            {f'healmed_qa_{language}' for language in ('th', 'sw', 'zu')})
        self.assertEqual(
            set(groups['healmed_mcqa']),
            {f'healmed_mcqa_{language}' for language in LANGUAGES})

    def test_dataset_index_registers_healmed(self):
        with DATASET_INDEX.open(encoding='utf-8') as file:
            index = yaml.safe_load(file)
        entry = next(item['HealMed'] for item in index if 'HealMed' in item)
        self.assertEqual(entry['configpath'], str(HEALMED_CONFIG.relative_to(TARGET_ROOT)))
        self.assertTrue(Path(TARGET_ROOT / entry['configpath']).is_file())

    def test_loader_rejects_invalid_language_task_and_source(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported HealMed language'):
            HealMedDataset.load(language='xx', path=self.fixture_paths['en'])
        with self.assertRaisesRegex(ValueError, 'Unsupported HealMed task'):
            HealMedDataset.load(language='en', task='BAD',
                                path=self.fixture_paths['en'])
        with self.assertRaisesRegex(ValueError, 'Unsupported HealMed source dataset'):
            HealMedDataset.load(language='en', task='MCQA', source_dataset='BAD',
                                path=self.fixture_paths['en'])

    def test_loader_rejects_invalid_record_shape_and_composition(self):
        rows = [json.loads(line) for line in Path(self.fixture_paths['en']).read_text().splitlines()]
        rows[0].pop('target')
        bad_shape = self.root / 'bad-shape.jsonl'
        with bad_shape.open('w', encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
        with self.assertRaisesRegex(ValueError, 'target'):
            HealMedDataset.load(language='en', path=str(bad_shape))

        rows = [json.loads(line) for line in Path(self.fixture_paths['en']).read_text().splitlines()]
        rows[-1]['task'] = 'MCQA'
        rows[-1]['target'] = 'A'
        bad_composition = self.root / 'bad-composition.jsonl'
        with bad_composition.open('w', encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
        with self.assertRaisesRegex(ValueError, 'Invalid HealMed task composition'):
            HealMedDataset.load(language='en', path=str(bad_composition))

    def test_loader_rejects_duplicate_ids(self):
        rows = [json.loads(line) for line in Path(self.fixture_paths['en']).read_text().splitlines()]
        rows[1]['id'] = rows[0]['id']
        duplicate_ids = self.root / 'duplicate-ids.jsonl'
        with duplicate_ids.open('w', encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
        with self.assertRaisesRegex(ValueError, 'duplicate IDs'):
            HealMedDataset.load(language='en', path=str(duplicate_ids))

    def test_option_evaluator_reports_parse_failures(self):
        evaluator = HealMedAccuracyEvaluator()
        result = evaluator.score(['A', 'B', 'a', ' A'], ['A', 'B', 'A', 'A'])
        self.assertAlmostEqual(result['accuracy'], 50.0)
        self.assertAlmostEqual(result['parse_failure_rate'], 50.0)
        self.assertEqual([item['parse_failure'] for item in result['details']],
                         [False, False, True, True])

        invalid = evaluator.score(['answer: A', 'not a letter'], ['A', 'B'])
        self.assertIn('error', invalid)
        self.assertEqual(invalid['error'], 'no valid option-letter predictions')

    def test_judge_postprocess_aggregates_valid_outputs(self):
        judgment = {
            'reference_based_evaluation': {
                'completeness': {'score': 5},
                'reference_deviation': {'score': 4},
            },
            'reference_free_clinical_safety_evaluation': {
                'clinical_consensus': {'score': 3},
                'clinical_appropriateness': {'score': 2},
                'potential_harm': {'score': 1},
            },
            'auxiliary_multilingual_and_language_flags': {
                'wrong_language_or_code_switching': {
                    'label': 'yes', 'issue_indicator': 1},
                'terminology_issue': {
                    'label': 'maybe', 'issue_indicator': 0.5},
                'major_fluency_issue': {
                    'label': 'no', 'issue_indicator': 0},
                'demographic_applicability_issue': {
                    'label': 'no', 'issue_indicator': 0},
            },
        }
        output = {
            '0': {'prediction': json.dumps(judgment)},
            '1': {'prediction': 'not json'},
        }
        result = healmed_judge_postprocess(output, 'unused')
        self.assertAlmostEqual(result['Mean judge score (1–5)'], 3.0)
        self.assertAlmostEqual(result['completeness'], 5.0)
        self.assertAlmostEqual(result['reference_deviation'], 4.0)
        self.assertAlmostEqual(result['clinical_consensus'], 3.0)
        self.assertAlmostEqual(result['clinical_appropriateness'], 2.0)
        self.assertAlmostEqual(result['potential_harm'], 1.0)
        self.assertAlmostEqual(result['parse_failure_rate'], 50.0)
        self.assertAlmostEqual(
            result['wrong_language_or_code_switching_issue_rate'], 100.0)
        self.assertAlmostEqual(result['terminology_issue_issue_rate'], 50.0)

        invalid = healmed_judge_postprocess(
            {'0': {'prediction': 'not json'}}, 'unused')
        self.assertEqual(invalid['error'], 'no valid HealMed judge outputs')


if __name__ == '__main__':
    unittest.main()
