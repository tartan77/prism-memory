# Dev-only tuning attempt (2026-12-29) — rejected, engine reverted

Goal: stop stable/noisy facts from staying `contested`/`pending` so bundle questions can use them.
All selection was done on `data/dev.json` (3 personas / 75 questions); the archived
`configs/frozen.yaml`, frozen artifact, and `results/test-offline-ce798b8733.json` were untouched.

| File | Config | Split | PRISM all | PRISM current | Bundle |
|---|---|---|---:|---:|---:|
| `dev-offline-cb4ce06752.json` | changed=0.50, margin=0.55, contested 0.45-0.55 | dev (tuning) | 96.00% | 100.00% | 3/3 (100%) |
| `newtest-offline-74bb1cc8ae.json` | same aggressive config | fresh seed 2073 | 51.33% | 83.33% | 9/108 (8.33%) |
| `dev-offline-f3b12a7d02.json` | changed=0.80, margin=0.55, contested 0.45-0.55 | dev (tuning) | 69.33% | 91.67% | 9/27 (33.33%) |
| `newtest2-offline-8ebe3e2e45.json` | same conservative config | fresh seed 2074 | 62.33% | 83.33% | 36/108 (33.33%) |
| `newtest2-offline-84f0e4deb9.json` | reverted baseline (no tuning) | fresh seed 2074 | 61.00% | 84.38% | 27/108 (25.00%) |
| `test-offline-185b44e5b1.json` | aggressive config | original test | 51.00% | 81.25% | 9/108 (8.33%) |
| `test-offline-85ce71c98b.json` | conservative config | original test | 55.00% | 83.33% | 18/108 (16.67%) |

Conclusion: the dev-only tuning did not generalise; both variants regressed on the original
test split vs the archived engine baseline (66.67% all / 90.62% current / bundle 36/108).
The belief-engine tuning was reverted; the shipped engine is unchanged. Bundle questions
remain an honest failure mode (root cause: required facts not promoted to active/approved
memories in time, plus synthetic noise/conditional modelling).
