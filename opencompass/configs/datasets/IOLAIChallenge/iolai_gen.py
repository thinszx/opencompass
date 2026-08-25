from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.datasets import IOLAIDataset, IOLAIEvaluator

iolai_reader_cfg = dict(
    input_columns=['context', 'query'],
    output_column='answer',
)

iolai_infer_cfg = dict(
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
                        'Context: {context}\n\n'
                        'Question: {query}\n\n'
                        'Answer every numbered (or lettered) item in the question, '
                        'in order. Return either a JSON list of strings, or one '
                        'answer per line (no numbering).'
                    ),
                ),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

iolai_eval_cfg = dict(
    evaluator=dict(type=IOLAIEvaluator),
)

iolai_datasets = [
    dict(
        abbr='iolai',
        type=IOLAIDataset,
        path='iolaichallenge',
        reader_cfg=iolai_reader_cfg,
        infer_cfg=iolai_infer_cfg,
        eval_cfg=iolai_eval_cfg,
    )
]
