# CAT-1 Presentation (12 slides with speaker notes)

1. **PRISM Memory — Worklet 2**
   *Speaker:* We build the Persona Memory, Retrieval, Inference, and Agentic Write layer of the Trust-Aware Personal Digital Twin. Memory supplies evidence and confidence — never permission to act (`authorization: not_determined_by_memory`).
2. **System Architecture & Boundaries**
   *Speaker:* Worklet 1 sends 30-second perception windows (provisional JSON/Protobuf contract isolated in `worklet1_adapter.py`). Our FastAPI service feeds Worklet 3 downstream with cited memories, policies, conflicts, and latency metrics. Schema integration is deferred per supervisor guidance.
3. **The Core Problem: Pseudo-Replication & Drift**
   *Speaker:* A single 60-minute meeting produces 120 correlated 30-second windows. Counting windows independently inflates confidence from **0.6255 → 0.9879**. Real users also show noise, outliers, preference drift, and context-dependent exceptions.
4. **Related Work (18 Verified arXiv Abstracts)**
   *Speaker:* We do not claim Bayesian memory, RAG, confidence scores, or adaptive schemas as novel — citing Nous, PreCoMem, GAPMem, HabitusMem, CALM, MMA, CAPTURE, SensorPersona, TANGLE, LightMem-Ego, PersonaAgent, Mem0, A-MEM, and Zep.
5. **Candidate Contribution**
   *Speaker:* Our narrow candidate novelty is the joint protocol: (1) episode-level de-duplication of fixed-duration windows, (2) quality/coverage/missingness-weighted Beta posteriors (missing modality capped at 0.67), (3) closed-form 3-way `stable` / `changed` / `conditional` test with confounding check, and (4) strict separation of memory from action authority.
6. **10-Node Inspectable Write Agent**
   *Speaker:* `consent_gate → normalise → episode → extract → validate → resolve → compare → decide → commit → audit`. Structured perception uses deterministic extraction; free-text extraction requires verbatim source quotes and quarantines on failure.
7. **Inference Engine (5 Deterministic Detectors)**
   *Speaker:* Upgraded with context-conditioned habits, circular-statistics time-of-day routines (mean hour + resultant length R), frequent places, relationship patterns, and preference trends — plus `verify_hypothesis()` to reject unsupported LLM hypotheses.
8. **Primary Benchmark Results (`results/test-offline-ce798b8733.json`)**
   *Speaker:* On the frozen 96 current-state test questions, PRISM achieves **89.58%** vs best comparator `hybrid` **71.88%** (**+17.71 pp, +24.64% rel**, 95% CI **[+14.58, +20.83] pp**, McNemar **p = 0.00232**). Action predictor Config E beats flat A by **+5.46 pp** (11,340 test events).
9. **Component-by-Component Ablations (`results/extended-eval-test-3d02d189f7.json`)**
   *Speaker:* Post-audit `prism_full` scores **90.62%** current-state. Removing the 3-way hypothesis test drops **-22.92 pp** (p=0.0001); removing quality/missingness drops **-3.12 pp**; removing episode grouping drops **-2.08 pp**. Raw-episode fallback raises Recall@5 to **89.38%** but hurts current-state accuracy by **-18.75 pp** by bypassing governance.
10. **Persona Memory Quantification & Latency**
    *Speaker:* **100.00%** full-chain reference validity (383/383 refs). Calibration (dev-fit → test): Platt lowers Brier **0.0461 → 0.0315**; Isotonic lowers ECE **0.1292 → 0.0417**. Feedback gain **+8.33 pp** (90.62% → 98.96%). **70.0×** storage compression per 100 episodes. Warm 10k-memory retrieval **p95 = 8.66 ms** (target ≤ 500 ms met); API in-process **p95 = 2.22 ms**. On the seeded 4-persona × 4-relationship benchmark (192 test interactions), PRISM scores **64.58%** vs flat **54.17%** (+10.42 pp).
11. **Live Demo (`prism demo`)**
    *Speaker:* Show the 8-stage deterministic replay: 120 windows → 1 episode, provisional vs active belief, contact-scoped exception, user correction retraction, changed habit with `as_of` reconstruction, rejected bystander injection, and downstream context payload. **265/265 pytest tests pass**, including 73 security tests.
12. **Honest Limitations & Roadmap**
    *Speaker:* On real AMI 2018 notifications (10,355 test events, corrected delayed-label protocol), PRISM reaches **74.03%** vs flat **69.87%** (+4.16 pp, 95% CI [-1.98, +10.10] — not significant) and vs last-write **67.38%**. The gain comes from **screen state** (+4.98 pp); episode grouping actually costs **-1.40 pp**, and the best non-PRISM ablation row is **75.43%** at **-1.40 pp** vs PRISM. This is an adapter-local predictor, not the full belief engine. Mem0 & A-MEM subprocess adapters are ready but `NOT RUN`; no live-LLM/7B agentic results exist yet. BGE/MiniLM dense retrieval, LongMemEval, and LoCoMo are `NOT RUN`. Offline Recall@5/P@5/F1/MRR missed targets largely due to 5-predicate `bundle` partial abstentions (72/100 errors). Next: record the 3 videos ([DEMO_VIDEO_SCRIPT.md](DEMO_VIDEO_SCRIPT.md)), connect the ledger → appraiser → predictor pipeline, integrate the final Worklet 1 contract, and run external baselines.
