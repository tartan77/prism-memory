# Viva Q&A
1. What is Worklet 2? Persona memory, retrieval and inference.
2. Why memory? Context persists beyond one session.
3. What is RAG? Retrieve relevant evidence for generation; the offline rule is a diagnostic, not an LLM generator.
4. Why episode grouping? Correlated windows are not independent observations.
5. What is a beta prior? A two-parameter model for binary evidence with a uniform initial prior here.
6. What is confidence? Posterior mean from weighted evidence, not LLM judgment.
7. Why quality weights? Missing or weak signals should not have the same influence as stronger ones.
8. What does stable mean? A single outcome distribution explains observations.
9. What does changed mean? Two time segments are better supported.
10. What does conditional mean? Outcomes depend on observed context.
11. What is confounding? Context and time coincide, so we cannot identify which caused change.
12. Why ask users? Avoid overconfident resolution of underdetermined conflicts.
13. Can memory authorize actions? No; the response explicitly disclaims authorization.
14. How is scope enforced? User, scope and sensitivity filters run before search.
15. What is FTS5? SQLite full-text index with BM25 ranking.
16. Why hybrid? Complementary rankings may improve retrieval; current implementation is lexical fallback.
17. What is RRF? Weighted reciprocal rank fusion.
18. How is feedback applied? Authenticated correction adds high-reliability evidence and retracts the old belief.
19. How is erasure handled? Delete source event content and rebuild derived tables/indexes; replay tombstones block erased event IDs.
20. What is new? Candidate combination, not established novelty; full-text audit required.
21. Is your dataset real? Mostly synthetic (PRISM-Persona and the 4-persona/4-relationship set). We also ran one real public dataset, AMI 2018 smartphone notifications (10,355 chronological test events); it tests notification responsiveness, not full persona memory.
22. What is the primary metric? Current-state accuracy; measured offline and reported in EVALUATION.md.
23. Did you reproduce Mem0 and A-MEM? Not as a benchmark comparison. Both adapters ran 5-item live smoke tests with local `gemma2:2b` and BGE-small embeddings in dedicated venvs (5/5 adds, 2 searches, 0 adapter errors each; see `results/baseline_smoke_mem0.json` and `baseline_smoke_amem.json`); a full matched-protocol benchmark comparison is `NOT RUN`.
24. Where does it fail? Context ambiguity, limited recall, templated diagnostic, no verified neural retrieval or official handoff.
25. What is next? Integrate the final Worklet 1 perception handoff and Worklet 3 Stakes Gate, run the full matched Mem0/A-MEM benchmarks, run a 7B/Qwen evaluation on a GPU (e.g. Colab T4), and record the demo videos. The ledger to appraiser/predictor path is already wired at `POST /v1/claim` (`w2_to_w3.claim.v1`); 5-item live baseline smoke tests and a CPU `gemma2:2b` agentic evaluation have been run.
26. What did the real AMI 2018 run show? With delayed labels, PRISM reaches 74.03% vs flat 69.87% (+4.16 pp, 95% CI [-1.98, +10.10], not significant) and vs last-write 67.38% (+6.65 pp). The gain comes from screen state (+4.98 pp); episode grouping costs -1.40 pp, and the best non-PRISM ablation row is 75.43%. It is an adapter-local replay predictor, not the full belief engine.
27. Was the earlier 75.48% AMI number wrong? Yes — it learned labels before they could have been observed and gave PRISM extra features the flat baseline lacked. The corrected delayed-label run supersedes it; always quote 74.03%, not 75.48%.
28. Why keep a real-data result that is weaker than the synthetic one? Because it is honest evidence about where the method works: the synthetic ablation supports episode grouping, while AMI 2018 does not. Reporting both is better than hiding a negative result.
29. Is the system LLM/agentic-driven today? The write pipeline, retrieval, inference engine, FastAPI service, and core evaluation are deterministic and measured. A live-LLM agentic evaluation was run on CPU with local `gemma2:2b` (`results/agentic_eval.json`: 60 scenarios, 68.33% claim accuracy, 60.00% top-1, 45% rule fallback, 0 unapproved leaks), so the LLM path is live but its own accuracy is weak; `qwen2.5:7b` was not pulled and the QLoRA 7B notebook has no measured results.
30. How does the ledger connect to appraisal and prediction? `POST /v1/claim` (`src/prism_memory/pipeline.py`) reads only approved+active beliefs in the caller's scopes and sensitivities, maps qualifying action-tendency beliefs into the gated appraiser, runs the rule-based predictor, maps its actions onto the contract's `ActionEnum` by event type, and returns a `w2_to_w3.claim.v1` document with `evidence`, `memory` (belief and episode refs), `retrieved_memories`, and ranked `predicted_user_actions`. It never authorizes an action (`authorization: not_determined_by_memory`, `advisory.authoritative: false`), and caller-supplied memories are rejected with 422. It is an integration of the existing components, not the learned Config E predictor or the full belief engine.
31. Is `claim.v1` an official team contract? Yes — `contracts/claim_v1.schema.json` is a verbatim copy of the supplied Team 2 -> 3 lean standalone schema (`w2_to_w3.claim.v1`, contract version `1.3.0-lean`, schema title "PRISM Claim V1 (lean, standalone)"). The service adds allowed extra top-level fields (`authorization`, `flags`, `appraisal_outcome`, `latency_ms`) and includes optional contract blocks `evidence`, `memory` and `retrieved_memories`. It does not emit the optional `claim_support`, `signal_availability` or independent `predictions` blocks because those are not computed yet.
32. What are the honest limits of the claim endpoint? It wraps the deterministic rule-based appraiser/predictor, not the learned hierarchical predictor; `prediction_status` is always `predicted` with four actions (no-memory falls back to `propose_time`), and both `confidence.claim` and `prediction_confidence.value` are marked `uncalibrated`. `sender` resolution/number verification and `sensitivity_flags` are `unknown`/`not_checked` because raw notification content is not analyzed, and `user_state`/`device_capabilities` are echoed metadata rather than inputs to appraisal. The standalone `serve/app.py` `/v1/appraise-predict` demo remains in-memory, and no Worklet 3 Stakes Gate authorizes actions.
