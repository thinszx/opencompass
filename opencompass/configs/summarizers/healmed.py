HEALMED_LANGUAGES = ('en', 'de', 'es', 'pt', 'ja', 'zh', 'th', 'sw', 'zu')
HEALMED_HIGHER_RESOURCE = ('en', 'de', 'es', 'pt', 'ja', 'zh')
HEALMED_LOWER_RESOURCE = ('th', 'sw', 'zu')
HEALMED_TASKS = ('mcqa', 'nli', 'qa')
HEALMED_SOURCES = {
    'mcqa': ('HeadQA', 'MMLU-Pro', 'MedExpQA', 'MedQA'),
    'nli': ('BioNLI', ),
    'qa': ('ExpertQA-Bio', 'ExpertQA-Med', 'LiveQA'),
}

healmed_summary_groups = []
for task in HEALMED_TASKS:
    for language in HEALMED_LANGUAGES:
        subsets = [
            f'healmed_{task}_{language}_{source.replace("-", "_").lower()}'
            for source in HEALMED_SOURCES[task]
        ]
        healmed_summary_groups.append(
            dict(name=f'healmed_{task}_{language}', subsets=subsets))
    healmed_summary_groups.append(
        dict(name=f'healmed_{task}',
             subsets=[f'healmed_{task}_{language}'
                      for language in HEALMED_LANGUAGES]))

healmed_summary_groups.extend([
    dict(
        name='healmed_qa_higher_resource',
        subsets=[
            f'healmed_qa_{language}'
            for language in HEALMED_HIGHER_RESOURCE
        ],
    ),
    dict(
        name='healmed_qa_lower_resource',
        subsets=[
            f'healmed_qa_{language}' for language in HEALMED_LOWER_RESOURCE
        ],
    ),
])

summarizer = dict(
    dataset_abbrs=[
        'healmed_mcqa',
        'healmed_nli',
        'healmed_qa',
        'healmed_qa_higher_resource',
        'healmed_qa_lower_resource',
    ] + [
        f'healmed_{task}_{language}'
        for task in HEALMED_TASKS
        for language in HEALMED_LANGUAGES
    ],
    summary_groups=healmed_summary_groups,
)
