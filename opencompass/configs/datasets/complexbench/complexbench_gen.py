from opencompass.datasets import ComplexBenchDataset, ComplexBenchEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

complexbench_reader_cfg = dict(
    input_columns=['instruction'],
    output_column='instruction',
)

complexbench_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='HUMAN', prompt='{instruction}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, max_out_len=8192),
)

complexbench_eval_cfg = dict(
    evaluator=dict(
        type=ComplexBenchEvaluator,
        judge_cfg=dict(),
    ),
    pred_role='BOT',
)

complexbench_datasets = [
    dict(
        abbr='complexbench',
        type=ComplexBenchDataset,
        path='complexbench',
        reader_cfg=complexbench_reader_cfg,
        infer_cfg=complexbench_infer_cfg,
        eval_cfg=complexbench_eval_cfg,
    )
]
