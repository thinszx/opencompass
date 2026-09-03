import os

from opencompass.datasets import (
    ClinicalErrorDetectionDataset,
    ClinicalErrorDetectionEvaluator,
)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


DATA_ROOT = os.environ.get('CLINICAL_ERROR_DETECTION_DATA_DIR',
                           'opencompass/clinical_error_detection')
PROMPT_STYLE = os.environ.get('CLINICAL_ERROR_DETECTION_PROMPT_STYLE',
                              'neutral')

_reader_cfg = dict(
    input_columns=['prompt', 'system_prompt'], output_column='label')

def _dataset_entry(abbr, dataset_name):
    return dict(
        abbr=abbr,
        type=ClinicalErrorDetectionDataset,
        data_root=DATA_ROOT,
        dataset_name=dataset_name,
        prompt_style=PROMPT_STYLE,
        reader_cfg=_reader_cfg,
        infer_cfg=_dataset_entry_infer_cfg(dataset_name),
        eval_cfg=dict(
            evaluator=dict(
                type=ClinicalErrorDetectionEvaluator,
                data_root=DATA_ROOT,
                dataset_name=dataset_name,
            ),
        ),
)


def _dataset_entry_infer_cfg(dataset_name):
    return dict(
        prompt_template=dict(
            type=RawPromptTemplate,
            messages=[
                dict(role='system', content='{system_prompt}'),
                dict(role='user', content='{prompt}'),
            ],
        ),
        retriever=dict(type=ZeroRetriever),
        inferencer=dict(type=GenInferencer, max_out_len=512),
    )


clinical_error_detection_datasets = [
    _dataset_entry('clinical_error_detection_ms', 'ms'),
    _dataset_entry('clinical_error_detection_mederrbench_en', 'mederrbench_en'),
    _dataset_entry('clinical_error_detection_mederrbench_cn', 'mederrbench_cn'),
    _dataset_entry('clinical_error_detection_medrect_ja', 'medrect_ja'),
]
