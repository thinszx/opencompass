from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import ChatInferencer
from opencompass.openicl.icl_evaluator import ClinicalErrorDetectionEvaluator
from opencompass.datasets import ClinicalErrorDetectionDataset

# ─── MS-Test ────────────────────────────────────────────────────────────────

MS_Test_reader_cfg = dict(
    input_columns=['medical_note'],
    output_column='gold',
)

MS_Test_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='SYSTEM', prompt='{system_prompt}'),
                dict(role='HUMAN', prompt='{user_prompt}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=ChatInferencer),
)

MS_Test_eval_cfg = dict(
    evaluator=dict(
        type=ClinicalErrorDetectionEvaluator,
        dataset_id='MS_Test',
    ),
)

MS_Test_datasets = [
    dict(
        abbr='MS-Test',
        type=ClinicalErrorDetectionDataset,
        path='./data/MS-Test.csv',
        dataset_id='MS_Test',
        prompt_version='neutral',
        reader_cfg=MS_Test_reader_cfg,
        infer_cfg=MS_Test_infer_cfg,
        eval_cfg=MS_Test_eval_cfg,
    ),
]

# ─── MedErrBench-EN ─────────────────────────────────────────────────────────

MedErrBench_EN_reader_cfg = dict(
    input_columns=['medical_note'],
    output_column='gold',
)

MedErrBench_EN_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='SYSTEM', prompt='{system_prompt}'),
                dict(role='HUMAN', prompt='{user_prompt}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=ChatInferencer),
)

MedErrBench_EN_eval_cfg = dict(
    evaluator=dict(
        type=ClinicalErrorDetectionEvaluator,
        dataset_id='MedErrBench_EN_Test',
    ),
)

MedErrBench_EN_datasets = [
    dict(
        abbr='MedErrBench-EN',
        type=ClinicalErrorDetectionDataset,
        path='./data/MedErrBench-EN-Test.csv',
        dataset_id='MedErrBench_EN_Test',
        prompt_version='neutral',
        reader_cfg=MedErrBench_EN_reader_cfg,
        infer_cfg=MedErrBench_EN_infer_cfg,
        eval_cfg=MedErrBench_EN_eval_cfg,
    ),
]

# ─── MedErrBench-CN ─────────────────────────────────────────────────────────

MedErrBench_CN_reader_cfg = dict(
    input_columns=['medical_note'],
    output_column='gold',
)

MedErrBench_CN_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='SYSTEM', prompt='{system_prompt}'),
                dict(role='HUMAN', prompt='{user_prompt}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=ChatInferencer),
)

MedErrBench_CN_eval_cfg = dict(
    evaluator=dict(
        type=ClinicalErrorDetectionEvaluator,
        dataset_id='MedErrBench_CN_Test',
    ),
)

MedErrBench_CN_datasets = [
    dict(
        abbr='MedErrBench-CN',
        type=ClinicalErrorDetectionDataset,
        path='./data/MedErrBench-CN-Test.csv',
        dataset_id='MedErrBench_CN_Test',
        prompt_version='neutral',
        reader_cfg=MedErrBench_CN_reader_cfg,
        infer_cfg=MedErrBench_CN_infer_cfg,
        eval_cfg=MedErrBench_CN_eval_cfg,
    ),
]

# ─── MedRECT-JA ─────────────────────────────────────────────────────────────

MedRECT_JA_reader_cfg = dict(
    input_columns=['medical_note'],
    output_column='gold',
)

MedRECT_JA_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='SYSTEM', prompt='{system_prompt}'),
                dict(role='HUMAN', prompt='{user_prompt}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=ChatInferencer),
)

MedRECT_JA_eval_cfg = dict(
    evaluator=dict(
        type=ClinicalErrorDetectionEvaluator,
        dataset_id='MedRECT_JA_Test',
    ),
)

MedRECT_JA_datasets = [
    dict(
        abbr='MedRECT-JA',
        type=ClinicalErrorDetectionDataset,
        path='./data/MedRECT-JA-Test.csv',
        dataset_id='MedRECT_JA_Test',
        prompt_version='neutral',
        reader_cfg=MedRECT_JA_reader_cfg,
        infer_cfg=MedRECT_JA_infer_cfg,
        eval_cfg=MedRECT_JA_eval_cfg,
    ),
]
