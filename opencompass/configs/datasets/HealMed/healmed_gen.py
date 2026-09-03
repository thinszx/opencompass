import os

from opencompass.datasets import HealMedAccuracyEvaluator, HealMedDataset
from opencompass.datasets.healmed_prompts import (HEALMED_JUDGE_SYSTEM_PROMPT,
                                                  HEALMED_JUDGE_USER_PROMPT,
                                                  HEALMED_PROMPTS,
                                                  HEALMED_SYSTEM_INSTRUCTION)
from opencompass.evaluator import GenericLLMEvaluator
from opencompass.models.openai_api import OPENAISDK_API_BASE, OpenAISDK
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

HEALMED_LANGUAGES = ('en', 'de', 'es', 'pt', 'ja', 'zh', 'th', 'sw', 'zu')
HEALMED_TASKS = {
    'MCQA': ('HeadQA', 'MMLU-Pro', 'MedExpQA', 'MedQA'),
    'NLI': ('BioNLI', ),
    'QA': ('ExpertQA-Bio', 'ExpertQA-Med', 'LiveQA'),
}
HEALMED_PROMPTS = HEALMED_PROMPTS.build()
HEALMED_SYSTEM_INSTRUCTION = HEALMED_SYSTEM_INSTRUCTION.build()
HEALMED_JUDGE_SYSTEM_PROMPT = HEALMED_JUDGE_SYSTEM_PROMPT.build()
HEALMED_JUDGE_USER_PROMPT = HEALMED_JUDGE_USER_PROMPT.build()
OPENAISDK_API_BASE = OPENAISDK_API_BASE.build()

_judge_model_name = os.environ.get('OC_JUDGE_MODEL')
if not _judge_model_name:
    raise ValueError('OC_JUDGE_MODEL must be set for the HealMed QA judge')

judge_model = dict(
    type=OpenAISDK,
    path=_judge_model_name,
    key=os.environ.get('OC_JUDGE_API_KEY', 'ENV'),
    openai_api_base=os.environ.get('OC_JUDGE_API_BASE',
                                   OPENAISDK_API_BASE),
    max_out_len=4096,
    temperature=None,
)

healmed_datasets = []

for language in HEALMED_LANGUAGES:
    for task, source_datasets in HEALMED_TASKS.items():
        for source_dataset in source_datasets:
            reader_cfg = dict(
                input_columns=['question'],
                output_column='target',
                train_split='test',
                test_split='test',
            )
            infer_cfg = dict(
                prompt_template=dict(
                    type=PromptTemplate,
                    template=dict(
                        begin=[
                            dict(
                                role='SYSTEM',
                                fallback_role='HUMAN',
                                prompt=HEALMED_SYSTEM_INSTRUCTION,
                            )
                        ],
                        round=[
                            dict(
                                role='HUMAN',
                                prompt=HEALMED_PROMPTS[task][language],
                            )
                        ],
                    ),
                ),
                retriever=dict(type=ZeroRetriever),
                inferencer=dict(
                    type=GenInferencer,
                    max_out_len=32 if task in {'MCQA', 'NLI'} else 2048,
                ),
            )

            if task in {'MCQA', 'NLI'}:
                eval_cfg = dict(evaluator=dict(type=HealMedAccuracyEvaluator))
            else:
                qa_reader_cfg = dict(
                    input_columns=['language', 'question', 'target'],
                    output_column='target',
                    train_split='test',
                    test_split='test',
                )
                eval_cfg = dict(
                    evaluator=dict(
                        type=GenericLLMEvaluator,
                        prompt_template=dict(
                            type=PromptTemplate,
                            template=dict(
                                begin=[
                                    dict(
                                        role='SYSTEM',
                                        fallback_role='HUMAN',
                                        prompt=HEALMED_JUDGE_SYSTEM_PROMPT,
                                    )
                                ],
                                round=[
                                    dict(
                                        role='HUMAN',
                                        prompt=HEALMED_JUDGE_USER_PROMPT,
                                    )
                                ],
                            ),
                        ),
                        dataset_cfg=dict(
                            type=HealMedDataset,
                            language=language,
                            task='QA',
                            source_dataset=source_dataset,
                            reader_cfg=qa_reader_cfg,
                        ),
                        judge_cfg=judge_model,
                        dict_postprocessor=dict(type='healmed_judge_postprocess'),
                    ),
                )

            source_slug = source_dataset.replace('-', '_').lower()
            healmed_datasets.append(
                dict(
                    abbr=f'healmed_{task.lower()}_{language}_{source_slug}',
                    type=HealMedDataset,
                    language=language,
                    task=task,
                    source_dataset=source_dataset,
                    reader_cfg=reader_cfg,
                    infer_cfg=infer_cfg,
                    eval_cfg=eval_cfg,
                ))
