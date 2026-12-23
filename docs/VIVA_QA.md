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
23. Did you reproduce Mem0 and A-MEM? No, model and dependency access unavailable; NOT RUN.
24. Where does it fail? Context ambiguity, limited recall, templated diagnostic, no verified neural retrieval or official handoff.
25. What is next? Connect the ledger to the appraiser/predictor pipeline, run Mem0 and A-MEM, run the live-LLM/7B evaluation, and record the demo videos.
26. What did the real AMI 2018 run show? With delayed labels, PRISM reaches 74.03% vs flat 69.87% (+4.16 pp, 95% CI [-1.98, +10.10], not significant) and vs last-write 67.38% (+6.65 pp). The gain comes from screen state (+4.98 pp); episode grouping costs -1.40 pp, and the best non-PRISM ablation row is 75.43%. It is an adapter-local replay predictor, not the full belief engine.
27. Was the earlier 75.48% AMI number wrong? Yes — it learned labels before they could have been observed and gave PRISM extra features the flat baseline lacked. The corrected delayed-label run supersedes it; always quote 74.03%, not 75.48%.
28. Why keep a real-data result that is weaker than the synthetic one? Because it is honest evidence about where the method works: the synthetic ablation supports episode grouping, while AMI 2018 does not. Reporting both is better than hiding a negative result.
29. Is the system LLM/agentic-driven today? The write pipeline, retrieval, inference engine, FastAPI service, and evaluation are deterministic and measured. LLM-first agentic paths (persona tool-agent, QLoRA 7B notebook) are coded and offline-tested but have no measured results yet.
