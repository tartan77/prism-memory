# Four-user memory demo (Aarav, Meera, Kabir, Ananya)

This is a local, runnable, synthetic demo built from the four users in
`data/personas_4_rich.json`. It shows every user's L1–L4 contacts, predicts one
of four actions (`reply_now`, `wait`, `decline`, `propose_time`), lets the user
say what actually happened, saves that outcome to SQLite, and shows the
before/after probability, evidence-count, and learning-curve changes.

## Start (Windows)

Double-click `RUN_DEMO.bat`, or from this folder in PowerShell:

```powershell
python -m venv .venv-demo
.venv-demo\Scripts\python -m pip install -r requirements-render.txt
$env:PYTHONPATH="src"
.venv-demo\Scripts\python -m prism_memory.worklet2.mentor_demo
```

It opens `http://127.0.0.1:8765`. Press Ctrl+C in the window to stop. Learned
feedback is kept in `runtime/mentor_demo.sqlite`; **Reset demo data** deletes
and re-seeds it.

## Show it in this order

1. Pick a user in the top selector. **People (L1–L4)** shows all four levels for
   Aarav, Meera, Kabir, and Ananya.
2. **New event**: choose a person, activity, and part of day, then press
   **Predict what they do**. It shows the top action, all four probabilities,
   approved-action counts, and the evidence used.
3. Under **Tell PRISM what actually happened**, press the action the user
   actually took. Show the before/after table and the learning-curve card.
4. Press **Run the same event again** to see the changed prediction.
5. **Memory & learning** shows the learner's relationship levels, approved
   action beliefs, and the feedback rows saved in SQLite.
6. Restart the server (or close and re-run) and the learned feedback is still
   there. **Reset demo data** starts clean.

Try Meera → Friend (Neha) → work/night, predict, then say **replied now** to see
the probabilities shift immediately. A completely new action pattern may stay
`candidate/pending` until it has at least 3 observations across 2 different
days; the UI says so instead of pretending it changed the prediction.

## Say this honestly if asked

- All four users, their histories, and the callers are made up (synthetic).
- The four users and their `mom`, `friend`, `colleague`, and `delivery_person`
  contacts/history come from `data/personas_4_rich.json`.
- That file has no L4 contacts, so the L3 unsaved number and the L4 `spam` and
  `scam` callers are explicitly labelled extra synthetic demo contacts.
- `delivery_person` is shown as `delivery_partner` under the fixed relationship
  vocabulary; the original label is preserved in the source data.
- Predictions use deterministic context/recency weighting over approved action
  memory; there is no LLM and no 7B+ model. Probabilities are uncalibrated.
- PRISM predicts actions only and never drafts reply text. Memory never takes
  action or grants permission: `authorization: not_determined_by_memory`.
- No real phone calls or notifications are connected: the event and outcome are
  entered manually.
