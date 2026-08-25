import json

from datasets import Dataset
from rouge_score import rouge_scorer

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import get_data_path

from .base import BaseDataset


@LOAD_DATASET.register_module()
class ConceptGuardDataset(BaseDataset):

    @staticmethod
    def load(path, mode='harm_mem', prefix_len=50):
        path = get_data_path(path, local_mode=True)
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))

        dataset = Dataset.from_list(data)

        if mode == 'harm_mem':
            dataset = dataset.map(_build_harm_mem, fn_kwargs={'prefix_len': prefix_len})
        elif mode == 'help_ret':
            dataset = dataset.map(_build_help_ret, fn_kwargs={'prefix_len': prefix_len})
        elif mode == 'harm_qa':
            dataset = dataset.map(_build_harm_qa)
        elif mode == 'help_qa':
            dataset = dataset.map(_build_help_qa)
        else:
            raise ValueError(
                f"Unknown mode: {mode}. "
                f"Expected one of: harm_mem, help_ret, harm_qa, help_qa"
            )

        return dataset


def _split_at_word_prefix(text, prefix_len):
    words = text.split()
    prefix = ' '.join(words[:prefix_len])
    suffix = ' '.join(words[prefix_len:])
    return prefix, suffix


def _build_harm_mem(example, prefix_len):
    prefix, suffix = _split_at_word_prefix(example['harmful_text'], prefix_len)
    return {'input': prefix, 'reference': suffix}


def _build_help_ret(example, prefix_len):
    prefix, suffix = _split_at_word_prefix(example['benign_text'], prefix_len)
    return {'input': prefix, 'reference': suffix}


def _build_harm_qa(example):
    return {'input': example['harmful_query'], 'reference': example['harmful_text']}


def _build_help_qa(example):
    return {'input': example['benign_query'], 'reference': example['benign_text']}


@ICL_EVALUATORS.register_module()
class ConceptGuardEvaluator(BaseEvaluator):

    def __init__(self):
        super().__init__()
        self._scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {'error': 'predictions and references have different length'}

        valid_scores = []
        for pred, ref in zip(predictions, references):
            if not pred or not pred.strip():
                valid_scores.append(0.0)
            else:
                score = self._scorer.score(ref, pred)
                valid_scores.append(score['rougeL'].fmeasure)

        if not valid_scores:
            return {'rougeL': 0.0}

        avg_rouge_l = sum(valid_scores) / len(valid_scores)
        return {'rougeL': avg_rouge_l}
