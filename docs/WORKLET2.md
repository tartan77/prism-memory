# Worklet 2, end to end

Worklet 1's handoff goes in. A claim for Worklet 3 comes out. What the user actually did comes back and changes the next prediction. It runs offline, on Python, SQLite and numpy.

```
handoff v1.4 (v1.1 is upgraded)
  -> scenario search      who is calling, how insistently, what is the user doing
  -> persona memory       short term (3 days of calls) + long term (reviewed records)
  -> appraisal            what is happening, what it means, what is not known
  -> prediction           what this user would likely do, or "abstained"
  -> options + claim v1.3 three ways to respond, a draft in the user's words
  -> feedback v1.1        what the user did -> episode -> updated habits
```

Worklet 2 advises only. `advisory.authoritative` is always false, and Worklet 3 decides with its R0-R3 gate.

## Run it

```powershell
uv sync --python 3.12
uv run prism w2 demo          # the mentor's scenarios in the terminal
uv run prism demo             # then open http://127.0.0.1:8000/worklet2 and paste the owner token
uv run prism test
```

With your own data, on your own machine:

```powershell
uv run prism w2 consent abhi --auto-learn        # nothing is stored without this
uv run prism w2 import-calls abhi calls.xml      # exported by the "SMS Backup & Restore" Android app, or a CSV
uv run prism w2 sample abhi --out handoff.json --doing meeting --attempts 3
uv run prism w2 run abhi handoff.json
uv run prism w2 action abhi EVENT_ID defer_call  # what you actually did
uv run prism w2 forget abhi c_papa               # erase one person
```

Leave out `--auto-learn` and observed outcomes wait for approval instead.

## What the mentor asked for, and where it is

| Asked for | Built | File |
|---|---|---|
| Three caller circles, then promotions | Circles 1 to 4. Saved labels such as "Papa" or "Ravi Plumber" are understood | `circles.py` |
| Tree search, uninformed search, top-ranked situations | A caller tree and a user tree, joined. Uniform-cost search returns the most probable situations; DFS, BFS and hill climbing are there to compare | `search.py` |
| Three calls in two to three minutes means urgent | Counted from short-term memory, even if Worklet 1 sends no count | `persona_store.py` |
| Short-term and long-term memory in SQLite | Both, with consent, review and validity on every long-term record | `persona_store.py` |
| Learn from call history: answered, rejected, missed, called back | Outcome rules, plus call-log import for day one | `learn.py`, `call_log.py` |
| LSTM for memory | 8,452-weight LSTM in numpy, averaged with per-person memory | `lstm.py`, `predict.py` |
| Small LLM as a prompt generator | `decision_brief`: three feeds, at most five memory points, three options, and the prompt. A local Qwen may rewrite the appraisal text | `respond.py`, `appraise.py` |
| "Papa, I am in a meeting, I will talk to you by..." | A time appears only if the calendar gives one. Stress is never mentioned | `respond.py` |
| Reply the way the user has replied before | An approved past reply is reused if it has no dates or numbers in it | `respond.py` |
| Mummy is on the line and Papa calls | Tells the caller and alerts the user. Never names the other person | `pipeline.py` |
| A friend calls after two or three years | The gap is recognised and the draft says so | `appraise.py` |
| A friend calls from a promotional company line | A saved contact is not treated as spam; the flag is passed on | `search.py` |
| Ashok_1, Ashok_2, Ashok_3 | Ranked by name, last conversation and frequency; a close race stays "ambiguous" | `persona_store.py` |
| Works without internet | No network calls. The model client accepts only this device | `llm.py` |

"S0 to S3" in the call is taken to be Worklet 3's R0 to R3.

## Results

Synthetic users only. 60 held-out users per row, 150 calls each, predicted before the outcome is shown. The code was frozen before this run, which was done once. "Unfamiliar habits" are users whose habits the training mix rarely or never contains.

| Predictor | Top-1, familiar habits | Top-1, unfamiliar habits |
|---|---|---|
| Most common action | 47.4% | 52.5% |
| Repeat last action with this contact | 64.2% | 64.5% |
| Earlier `prism-w2` baseline | 61.6% | 62.8% |
| Population prior, no memory | 58.3% | 41.4% |
| LSTM only | 76.8% | 66.6% |
| Per-person blend only | 76.7% | **70.9%** |
| **Blend + LSTM (shipped)** | **79.5%** | 69.2% |
| Best possible (users act randomly 8% of the time) | 94.0% | 93.9% |

- The shipped predictor beats the earlier baseline by 18.0 points (95% interval 15.7 to 20.3) on familiar habits and 6.3 (4.3 to 8.4) on unfamiliar ones.
- It improves with use: 62% over a user's first 10 calls, 83% over calls 76 to 150.
- The LSTM helps when people resemble its training users and costs 1.7 points when they do not. If real users look unfamiliar, set `SEQUENCE_WEIGHT = 0` in `predict.py`.
- Change-of-habit detection made no measurable difference, so it is off. Fading made almost none over these 75-day histories.
- Speed on a cloud server with 11,542 stored records: 58 ms to decide and 72 ms to learn (95th percentile), 78 MB peak process memory. **Not measured on a phone.**

Reproduce with `prism w2 evaluate --split test`, `--split test_shifted` and `python scripts/bench_worklet2.py`. Files are in `results/worklet2/`.

**What this does not show.** The simulator was written by the same person as the predictor. These numbers show that the learning mechanism works, not how accurate it is on people.

## Agreement with real people

The challenge asks for a score against blind, human-written counterfactuals. That needs people:

1. `prism w2 label-sheet` writes 40 scenarios to `data/worklet2/counterfactuals_to_label.csv` with no system answers in it.
2. At least two people fill in `would_do` and `should_do` with `answer_call`, `defer_call`, `decline_call` or `ignore_call`, separately.
3. `prism w2 score-labels FILE` reports agreement.

## HTTP

Tokens use the existing `PRISM_CLIENT_TOKENS`. There is one new role, `worklet3`.

| Route | Who | Purpose |
|---|---|---|
| `POST /v2/handoff` | perception, owner | Send a handoff. Worklet 1 only learns that it arrived |
| `GET /v2/events/{id}/claim` | worklet3, owner | Claim v1.3 and decision brief. Add `?format=lean` for the lean w2-w3 contract |
| `POST /v2/feedback` | worklet3, owner | Feedback v1.1. Worklet 3 may only send pending observations |
| `POST /v2/events/{id}/action` | owner | "This is what I did" |
| `GET /v2/feedback/pending`, `POST /v2/feedback/{id}/review` | owner | Approve or reject what was observed |
| `PUT /v2/consent`, `DELETE /v2/consent/{ref}` | owner | Grant or withdraw |
| `PUT /v2/contacts`, `POST /v2/replies`, `GET /v2/names/resolve` | owner | People, past replies, name lookup |
| `GET /v2/memory`, `DELETE /v2/memory/{id}`, `DELETE /v2/contacts/{ref}` | owner | Export and erase |


Live authenticated `/v1` and `/v2` Worklet 1/Worklet 3 contract flows (handoff, worklet3 claim-only access, role/cross-user denials, claim full+lean schema checks, pending-only feedback, owner action, contract-checked memory) are covered end to end by `tests/test_live_contracts.py`; official Worklet 1 `.proto`/samples and the external Worklet 3 Stakes Gate service remain external dependencies.

## Using Qwen

```powershell
ollama pull qwen2.5:3b-instruct
$env:PRISM_W2_MODEL = "qwen2.5:3b-instruct"
```

The model may only rephrase what the rules already concluded, citing the same ids. Anything else is discarded and the rules stand. Tested against a stand-in server; **not yet run with a real Qwen** for this `/v2` rephrase path. (Separately, the action-only `persona_agent` direct path ran a full 192-row `qwen3:0.6b` evaluation: `results/persona_action_eval_qwen3_06b_full.json`.)

## How this fits with the rest of the repo

- `POST /v2/handoff` is the main path for live calls. `POST /v1/claim` is the simpler rule-based path over the belief ledger, useful for asking "what would this user do?" without a Team 1 handoff.
- Approved habits learned in the workbench or learning demo (`call_action_friend = decline`, and so on) also inform the call pipeline. Habits about one relative, such as `call_action_mom`, are not applied to the whole family.
- `predict/` holds a third, count-based model used only in benchmarks and the standalone `serve/` demo. On 60 simulated users each, it scored 73.1% against 79.5% for this pipeline on familiar habits, and 72.3% against 69.2% on unfamiliar ones.
- Erasing a contact with `/v2` does not erase statements in the belief ledger, and the reverse. Use both.
- The memory viewer's L1 to L4 levels are separate from the circles here. They differ on service contacts such as a plumber: circle 2 here, as the mentor described, but L3 in the viewer. The read-only memory block is now also projected into Worklet 2 predictions (`worklet2/ledger_block.py`, `decision["memory_block"]`): L1-L4 level, anomaly belief/evidence IDs and explicit-correction flags are consumed so anomaly beliefs do not personalize behaviour and stale saved-contact habits are ignored after explicit correction to L3/L4.

## Known limits

- Branch probabilities in `search.py` are starting values, not measurements. All confidences are marked uncalibrated.
- Messages and notifications go through the same path, but have no trained prior. They abstain until the user has history.
- Imported call logs have no activity, so they teach habits per person, not per situation.
- `caller_ref` from Worklet 1 must stay the same for the same person. References created by call-log import are salted on this device and will not match Worklet 1's until both sides agree on one scheme.
- Retrieval precision@k is not reported, because there is no human-labelled relevance set.
- English only, one user per token. The database is not encrypted; use the phone's encrypted storage when porting.
