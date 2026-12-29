# Blind two-person counterfactual labeling guide

Status: **prepared, not collected.** No human labels exist yet in this workspace.
Do not invent or cite agreement numbers until at least two people fill the sheets
independently without seeing system output.

## Sheets

- `counterfactuals_to_label.csv` - canonical blank sheet (40 scenarios).
- `counterfactuals_labeler1.csv` - copy for person 1 (`labeller` prefilled `labeler1`).
- `counterfactuals_labeler2.csv` - copy for person 2 (`labeller` prefilled `labeler2`).

Each person gets their own copy and must not discuss answers with the other until
both sheets are complete. The sheets contain no system outputs or expected labels.

## Allowed labels

For both `would_do` (what the user would probably do) and `should_do` (what the
assistant should advise), write exactly one of:

- `answer_call`
- `defer_call`
- `decline_call`
- `ignore_call`

Add optional free-text reasoning in `notes` only if useful. Do not change the
scenario columns.

## Scoring after collection

Run the existing evaluator on each completed sheet (one file at a time):

```powershell
$env:PYTHONPATH = "src"
python -m prism_memory w2 score-labels data/worklet2/counterfactuals_labeler1.csv
python -m prism_memory w2 score-labels data/worklet2/counterfactuals_labeler2.csv
```

Report each person's agreement separately, the number of skipped/unlabelled rows,
and inter-labeler agreement between `would_do` and between `should_do`. Do not
pool two people as if they were independent scenarios. Keep the raw filled CSV
files in `data/worklet2/` (remove personal names if needed; use `labeler1` and
`labeler2` pseudonyms).

## External blockers in this environment

No two independent human labelers, no real Worklet 1 JSON/protobuf samples beyond
the in-repo illustrative files, and no external Worklet 3 Stakes Gate service are
available in this coding session. Live in-repo contract tests cover the interfaces
(`tests/test_live_contracts.py`), but they are not external integration evidence.
