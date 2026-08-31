from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.datasets.iol_ai import IOLAIDataset, IOLAIEvaluator

iol_ai_reader_cfg = dict(
    input_columns=['context', 'query'],
    output_column='answer',
)

iol_ai_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(
                    role='HUMAN',
                    prompt=(
                        'You are solving an International Linguistics Olympiad '
                        'problem. All the information you need is contained in '
                        'the context below - no prior knowledge of this language '
                        'is required.\n\n'
                        '{context}\n\n'
                        '{query}\n\n'
                        'Answer every numbered item in order. Return your answers '
                        'as a JSON list of strings, or put each answer on its own line.'
                    ),
                ),
            ]
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

iol_ai_eval_cfg = dict(
    evaluator=dict(type=IOLAIEvaluator),
    pred_role='BOT',
)

iol_ai_datasets = [
    dict(
        type=IOLAIDataset,
        abbr='iol_ai',
        path='./data/iol_ai',
        reader_cfg=iol_ai_reader_cfg,
        infer_cfg=iol_ai_infer_cfg,
        eval_cfg=iol_ai_eval_cfg,
    ),
]
