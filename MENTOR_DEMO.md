# Mentor demo (four users)

## Start (Windows)
Double-click `RUN_DEMO.bat`. The first run needs internet. Or in PowerShell, from this folder:

    py -m venv .venv-demo
    .venv-demo\Scripts\python -m pip install -r requirements-render.txt
    $env:PYTHONPATH="src"
    .venv-demo\Scripts\python -m prism_memory.worklet2.mentor_demo

Open http://127.0.0.1:8765. Ctrl+C stops it. Data stays in `runtime/mentor_demo_4users.sqlite`.

## Show it in this order
Press **Reset demo data** first. Pick the user at the top.

1. **People tab**: each of Aarav, Meera, Kabir and Ananya has 10 saved people and 3 unsaved callers, in L1 to L4.
2. **Memory tab**: temporary and permanent memory, filtered by person or level.
3. User **Aarav**: type `Sneha is calling while I am in a meeting`, Read it, Predict. It says "call back / message later".
4. Under "What did you actually do?" press **let it ring**. The top prediction changes. Show the before and after table.
5. **Run the same event again**. Keep answering to build the learning curve.
6. Predict for Arjun, then **Record: had a fight**. He stays L1; the fight is temporary and marked as an anomaly.
7. Type `rohan texted me`. It asks which Rohan.
8. Switch to **Kabir**, then **Ananya**, and predict their school friend (Tanya, Nikhil) calling in a meeting: different habits, separate memory.
9. **Day 0 / Day 1 rules tab**: read the A-G options, the recommended C+B+F hybrid, the synthetic population prior (labelled "population prior - not personal yet"), the setup questions, the learning rules, the Worklet 1 priority/hint tables, and the richer observed outcomes. Use **Try a fresh profile** to see abstention with no setup answer and a stated-preference prediction after one setup answer. Nothing from the fresh profile is saved.
10. **Strong-habit guard**: with Aarav, Dad, call, free, give **decline** three times. The first is held short-term, the second counts both held and repeat, and the third asks "You've declined Dad 3 times. Has something changed?". Answer **yes**, **no**, or **no answer** and watch the effect described in the notice. A call you mark **not seen** adds no habit.
11. **Observed detail**: after an event, choose an optional observed detail (short/long answered call, fast/slow call-back, messaged instead, notification opened/dismissed/snoozed). It is shown in memory but never creates a fifth predicted action.
12. **Worklet 1 inputs**: pick a stress check-in 1-5 (converted to the 0..1 handoff scale) and optionally screen state / foreground app; they appear under "Worklet 1 inputs passed to memory".
13. Stop and start again. What it learned is still there.

## Say this honestly if asked
- All four users and all history are made up (synthetic).
- Mom, friend, colleague and delivery partner use each user's history from `data/personas_4_rich.json`. Its actions are read as: reply now = answer, propose time = call back, decline = decline, wait = let it ring.
  Its activities are read as: work and study = busy, commute = driving.
- That file has no dad, close friend, school friend, relative, family doctor, second colleague or unsaved callers. Their history was added for this demo.
- Predictions come from the Worklet 2 pipeline: a personal statistical blend plus a small LSTM. Confidence is not calibrated.
- The small language model is off unless `PRISM_W2_MODEL` is set and Ollama is running. It did not improve accuracy in our tests.
- "Read it" is keyword matching, not a language model. No real calls or notifications are connected.
- The learning curve is for one user, person and activity. It is not the model's overall accuracy.
- The fight is kept by the evidence ledger. It never changes the habit numbers.
- The Day 0 prior is synthetic and labelled "not personal yet"; a fresh profile with no setup answer abstains. In the fresh preview one setup answer ("call back later") currently gives call-back about 68%; an earlier prototype reached about 75%.
- The strong-habit starting values are 5 past cases, 70% share, 14-day hold, and a prompt after 3 repeats in 14 days. They are starting values to tune, not claims about real users.
- A call-back/message after a missed or declined call is a deferral, not ignoring; "not seen" never trains a habit. Short vs long answered calls and call-back speed are recorded detail/hints, not new predicted actions.
- Worklet 3 is not integrated here: the demo stops at an advisory response with `authorization: not_determined_by_memory`.
- Full rule explanation for the mentor: [docs/RULE_BASED_APPROACH.md](docs/RULE_BASED_APPROACH.md).
- The separate joined Worklet 1 → 2 → 3 demo is `RUN_INTEGRATION.bat` (terminal) and the read-only integration dashboard via `python -m uvicorn prism_memory.integration.api:app --port 8030`; its phone events are synthetic and the Worklet 3 endpoint is optional with a clearly labelled stand-in. See [docs/INTEGRATION_W1_W2_W3.md](docs/INTEGRATION_W1_W2_W3.md).
