# Clinical Error Detection

This benchmark requires four text-only test CSV files and one JSON pair index
in one data root:

- `MS-Test.csv`
- `MedErrBench-EN-Test.csv`
- `MedErrBench-CN-Test.csv`
- `MedRECT-JA-Test.csv`
- `MedRECT-JA-pairs.json`

Set `CLINICAL_ERROR_DETECTION_DATA_DIR` to that root before importing
`clinical_error_detection_gen.py`. The loader accepts the pinned repository
layout and validates the required CSV columns and row identifiers. The
`MedRECT-JA-pairs.json` file is a post-hoc evaluation index and is never
included in model prompts.

By default, constructing the datasets downloads the five pinned artifacts from
`healthylaife/paired-clinical-eval` at revision
`d7eb086c324b473c43a9de86e0e653a25d729835` into
`opencompass/clinical_error_detection`. Each artifact is verified by SHA-256.
Setting `CLINICAL_ERROR_DETECTION_DATA_DIR` selects an operator-provided root
and disables automatic download. The upstream repository is MIT-licensed.
