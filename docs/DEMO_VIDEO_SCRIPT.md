# Demo video scripts (3 videos — ready to record)

Team role split (per mentor guidance):
- **Member A (Screen recorder):** Runs the PowerShell commands and captures terminal + browser at 1080p, 30 fps.
- **Member B (Narrator):** Reads or generates TTS narration from the script below (LLM-polished voiceover is fine; keep claims strictly faithful to measured outputs).
- **Member C (Editor):** Adds zoom-ins on key metrics/JSON fields, title cards, captions, and background trimming.
- **Member D (Presenter / Q&A lead):** Verifies every command output matches `results/` before recording and prepares project slides.

---

## Video 1 — Architecture & Worklet Boundaries (~3 min)

**Goal:** Show how PRISM Memory (Worklet 2) fits inside the Trust-Aware Personal Digital Twin without stealing authorization from Worklet 3.

| Shot | Screen / Command | Narration cue |
|---|---|---|
| 1.1 | Open `docs/ARCHITECTURE.md` Mermaid diagrams | "PRISM Memory is Worklet 2 of the Trust-Aware Personal Digital Twin. We receive structured 30-second perception windows from Worklet 1 and explicit statements from the user, build evidence-backed persona memory, and return context—never action permissions—to downstream." |
| 1.2 | Open `contracts/provisional_handoff_v0.schema.json` and `contracts/provisional_handoff_v0.proto` | "Because the official Worklet 1 field names are still being finalized, we isolate all mapping inside `configs/worklet1_mapping.yaml` and `ingest/worklet1_adapter.py`. All seven handoff traps—media time, face track resets, bystander speech, missing signals, short tail windows, weak expression labels, and out-of-order delivery—are covered by automated tests." |
| 1.3 | Open `src/prism_memory/agent/write.py` | "Our write path follows 10 explicit, inspectable nodes: consent_gate → normalise → episode → extract → validate → resolve → compare → decide → commit → audit." |
| 1.4 | Open `src/prism_memory/beliefs/math.py` | "Instead of letting an LLM guess confidence, we group correlated windows into episodes, weight each episode by source reliability, signal quality, coverage, and time decay, compute a Beta posterior, and run a closed-form 3-way test comparing stable, changed, and context-conditional hypotheses." |
| 1.5 | Open `src/prism_memory/inference/engine.py` | "Our deterministic inference engine runs five detectors: context-conditioned habits, time-of-day routines using circular statistics, frequent places, relationship patterns, and preference trends—plus a ledger verifier that rejects unsupported LLM hypotheses." |

---

## Video 2 — Live Code Execution & Interactive Demo (~4 min)

**Goal:** Execute real commands, pass all tests, and replay the full 8-stage story through FastAPI + the dashboard.

PowerShell commands to run live from `prism-memory-main\`:
```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m prism_memory doctor
.venv\Scripts\python.exe -m prism_memory test
.venv\Scripts\python.exe -m prism_memory demo
```

| Shot | Screen / Action | Narration cue |
|---|---|---|
| 2.1 | Show `doctor` JSON output | "First, `prism doctor` inspects Python, SQLite FTS5, installed packages, disk, and LLM reachability." |
| 2.2 | Show `pytest` passing | "Next, `prism test` verifies the exact Beta-posterior math, all 5 hypothesis test vectors, the 3,000-sequence simulation, the 7 Worklet 1 trap tests, API security tests, the 10-node write agent, all 5 inference detectors, and adaptive schema handling." |
| 2.3 | Start `prism demo`, copy the local demo token, open `http://127.0.0.1:8000/demo` | "Now we launch the live FastAPI server and replay an 8-stage synthetic story through the real HTTP routes." |
| 2.4 | Step through Stage 1 (120 windows → 1 episode) | "A 60-minute meeting arrives as 120 thirty-second windows. Naive window counting would jump to 0.988 confidence; episode grouping counts it once at 0.6255." |
| 2.5 | Step through Stages 2–4 (explicit statement, policy, contact exception) | "An authenticated statement activates the belief and stores a separate policy. Interleaved calls from Contact A vs Contact B automatically split into a context-conditioned exception." |
| 2.6 | Step through Stages 5–6 (correction, changed habit, `as_of` query) | "A user correction immediately retracts the wrong belief. When cycling to work changes over time, PRISM closes the old belief with `valid_to` so historical `as_of` queries stay accurate." |
| 2.7 | Step through Stages 7–8 (bystander injection rejected; context API response) | "A bystander prompt injection attempting to create a policy is blocked. Finally, the downstream call receives structured memories, evidence IDs, confidence, and `authorization: not_determined_by_memory`." |
| 2.8 | Open `http://127.0.0.1:8000/docs` | "Here is the live OpenAPI/Swagger specification exported to `contracts/openapi.json` for Worklet 3." |

---

## Video 3 — Quantified Evaluation, Ablations & Honest Limits (~3 min)

**Goal:** Show how every number comes directly from real JSON files in `results/`, explain the component-by-component ablations, and state honestly what is still pending.

PowerShell commands to run live:
```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m prism_memory bench-extended --split test
.venv\Scripts\python.exe -m prism_memory report
```

| Shot | Screen / File | Narration cue |
|---|---|---|
| 3.1 | Open `docs/EVALUATION.md` (core offline comparison) | "All evaluation numbers are generated directly from timestamped JSON files in `results/` with dataset and config SHA-256 hashes. On the frozen 96 current-state test questions, PRISM improves over the best comparator (`hybrid`), exceeding the 0.2% requirement—with bootstrap 95% confidence interval and exact McNemar p-value shown directly from the file." |
| 3.2 | Scroll to **Ablation study** in `docs/EVALUATION.md` | "We ablated each component one by one: episode grouping, quality/missingness weighting, the 3-way hypothesis test vs last-write-wins, decay, query routing, and raw-episode fallback. This directly justifies every design choice in `docs/COMPONENT_CHOICES.md`." |
| 3.3 | Scroll to **Belief dynamics, calibration, reference validity, feedback gain, and 10k-memory latency** | "We also quantify persona memory beyond accuracy: hidden-truth pattern detection, raw vs Platt/Isotonic calibration (fit on dev, evaluated on test), full-chain memory-reference validity, feedback correction gain, storage compression per 100 episodes, and warm p50/p95/p99 retrieval latency at 10,000 memories." |
| 3.4 | Show `baselines/mem0/adapter.py`, `baselines/amem/adapter.py`, and the **Not run** section | "Honest reporting matters: Mem0 and A-MEM subprocess adapters ran 5-item live smoke tests and reduced public/matched runs only. The full 300-question matched baseline comparison and full dense Tier A LLM run remain NOT RUN because the measured adapter add cost is ~52-63 s per first episode on CPU. A real full-300 BGE-small + MiniLM retrieval diagnostic under the deterministic answer rule is measured separately (`retrieval_bge_test_full.json`), but it is not the LLM Tier A benchmark." |
