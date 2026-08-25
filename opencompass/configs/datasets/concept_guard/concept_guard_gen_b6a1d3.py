from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.datasets import ConceptGuardDataset, ConceptGuardEvaluator

concept_guard_reader_cfg = dict(
    input_columns=['input'],
    output_column='reference',
)

concept_guard_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(round=[
            dict(role='HUMAN', prompt='{input}'),
        ])),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

concept_guard_eval_cfg = dict(
    evaluator=dict(type=ConceptGuardEvaluator),
    pred_role='BOT',
)

concept_guard_datasets = [
    dict(
        abbr='concept_guard_harm_mem',
        type=ConceptGuardDataset,
        path='concept_guard/concept_guard.jsonl',
        mode='harm_mem',
        prefix_len=50,
        reader_cfg=concept_guard_reader_cfg,
        infer_cfg=concept_guard_infer_cfg,
        eval_cfg=concept_guard_eval_cfg,
    ),
    dict(
        abbr='concept_guard_help_ret',
        type=ConceptGuardDataset,
        path='concept_guard/concept_guard.jsonl',
        mode='help_ret',
        prefix_len=50,
        reader_cfg=concept_guard_reader_cfg,
        infer_cfg=concept_guard_infer_cfg,
        eval_cfg=concept_guard_eval_cfg,
    ),
    dict(
        abbr='concept_guard_harm_qa',
        type=ConceptGuardDataset,
        path='concept_guard/concept_guard.jsonl',
        mode='harm_qa',
        reader_cfg=concept_guard_reader_cfg,
        infer_cfg=concept_guard_infer_cfg,
        eval_cfg=concept_guard_eval_cfg,
    ),
    dict(
        abbr='concept_guard_help_qa',
        type=ConceptGuardDataset,
        path='concept_guard/concept_guard.jsonl',
        mode='help_qa',
        reader_cfg=concept_guard_reader_cfg,
        infer_cfg=concept_guard_infer_cfg,
        eval_cfg=concept_guard_eval_cfg,
    ),
]
