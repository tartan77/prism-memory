# Superseded artifacts (excluded from `docs/EVALUATION.md`)

These JSON files are self-generated pre-fix runs retained only for audit history.
They are outside the top-level `results/*-offline-*.json` / `results/extended-eval-*.json`
report globs so stale 100% P@5/Recall@5 claims (which included retrieval-only raw-evidence
fallback rows) are no longer rendered into the report.

Current artifacts:
- `../test-offline-75495095f7.json` — corrected full test run (grounded-only retrieval metrics)
- `../extended-eval-test-9511c701bb.json` — corrected 9-variant extended evaluation
- `../retrieval_bge_test_full.json` — corrected full-300 BGE+MiniLM diagnostic
- `../test-offline-ce798b8733.json` — protected frozen v0.1-offline artifact (unchanged)
