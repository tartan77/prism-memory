# Rule-based approach (mentor explanation)

This note explains how PRISM Memory works without pretending that a language model is doing the reasoning. Worklet 2 is a rule-and-count memory: rules decide what a situation means, what may be remembered, and what may be learned; a small statistical predictor and a tiny sequence model rank the four allowed actions. The optional language model only rephrases text that the rules already accepted.

## 1. Rule foundation

- **Fixed action space, never reply text.** Calls predict `answer_call`, `defer_call`, `decline_call` or `ignore_call` (the shared persona vocabulary maps these to `reply_now`, `wait`, `decline`, `propose_time`). Messages and notifications have their own three-action families. The system never generates or scores what to say.
- **Memory advises; it never authorizes.** Every claim and demo response keeps `authorization: not_determined_by_memory` and `advisory.authoritative: false`. Worklet 3 owns the permission / stakes decision.
- **Fixed relationship vocabulary.** One list is matched as whole normalised labels (case, spaces and hyphens ignored): L1 `mom`, `dad`, `close friend`; L2 `friend`, `school_friend`, `colleague`, `relative`; L3 `family_doctor`, `delivery_partner`, `unknown`; L4 `spam`, `scam`. `delivery_person` aliases to `delivery_partner`; anything unlisted becomes `unknown` (L3). There are no free-text friendship word sets.
- **Per-person tracking and latest explicit statement wins.** Each person has their own history. A later explicit user statement or correction replaces the effective relationship level and clears the "changed" flag when reverted. A one-off bad event (a fight, a declined or missed call) is a short-term anomaly and never changes the relationship level.

## 2. Shared query model

Every Worklet 1 handoff is normalised into one situation query used by all later stages, so scenario search, retrieval, appraisal and prediction ask the same question:

| Field | Used for |
|---|---|
| event type / event ref / occurred time | Which action family applies, time windows, expiry |
| contact reference and resolution status | Known person vs unresolved number; per-person history |
| relationship hint and source | Caller circle and fixed L1-L4 level |
| repeat count within a short window | Single / again / insistent caller branch |
| user activity, availability, calendar commitment, sleep/quiet hours | Free / busy / meeting / driving / sleeping state branch |
| stress score (0..1) | Calm / strained / unknown branch (a hint, not a diagnosis) |
| screen state and foreground app | Claim context and honesty about what was observed; hints only |
| consent scopes and privacy flags | Hard gate: no retrieval, learning or prediction without consent |

Missing fields stay missing and are listed as unknown; no stage invents a value. The same query model is what the merged handoff needs: call status + caller ID creates the episode, a call-back flag turns a declined/missed call into a deferral, saved vs unknown separates known from unknown on Day 0, earlier/missed calls in 24 hours raise urgency, and activity `walking`/`still`/`in vehicle` maps to free / free / possibly driving (in-vehicle is a hint, because a passenger is possible).

## 3. Interpretation mechanism

1. **Handoff intake** normalises Worklet 1 v1.4 (or upgrades v1.1), validates contracts, and keeps the raw observation/evidence ids.
2. **Two decision trees + uniform-cost search** rank the most likely situations:
   - Caller tree: known vs stranger -> circle 1-4 (or spam/promo branch) -> persistence (single / again / insistent).
   - User tree: engagement (free / busy / meeting / driving / sleeping / on_call / unknown) -> strain (calm / strained / unknown).
   - Every branch has a probability; cost is `-log(p)`, and best-first uniform-cost search returns the top three leaves without enumerating the whole tree. DFS/BFS/hill-climbing exist only for comparison. Branch probabilities are starting values, not measured facts.
   - Spam/promo lines weigh on strangers; a saved contact calling from a company line stays a known person and the flag is passed on. Failed number verification lowers trust in the saved identity.
3. **Retrieval** applies hard filters first (consent, approval, validity window, ownership, erasure, anomaly flags) and then ranks by relevance only: 0.5 scope match + 0.3 context match + 0.2 recency, with per-record quotas.
4. **Appraisal** states what is happening, what it means for the user, what is missing, and whether a saved name is ambiguous. It is template/rule text.
5. **Prediction** blends the population prior with personal evidence and a tiny LSTM; if there is no applicable personal evidence it abstains with a reason. Confidence is marked uncalibrated.
6. **Claim + options** gives three response options and a draft using the user's recorded style. The claim is advisory only. In the mentor demo the typed message box is keyword matching and says so; it is not an LLM.

## 4. Feedback loop and strong-habit guard

What the user actually did is stored as feedback, then as an episode, then consolidated into behaviour patterns. Observed outcomes are learned only with active learning consent; otherwise they wait for review. The person, activity, relationship and event type of the episode stay attached to the evidence.

The strong-habit guard protects against a single unusual case overwriting a stable habit:

- **Strong habit** (starting values, tune on development data only): at least **5** past cases in the same person/activity context with the same action in at least **70%** of them.
- **Normal action:** learned immediately.
- **Unusual action against a strong habit:** held short-term for **14 days**; it is not added to the habit and does not change the prediction. If the same unusual action repeats within 14 days, both the held case and the repeat are counted. If it never repeats, it stays out of the habit and expires.
- **Explicit user correction:** bypasses the hold and counts immediately (and is kept with a distinct "user correction" observation label).
- **Repeated unusual action prompt:** after 3 occurrences in 14 days, ask: "You've declined Ravi 3 times. Has something changed?" `Yes` promotes the held occurrences and stores a high-priority stated preference for the new behaviour; `No` keeps the old habit and excludes the recent repeats as temporary; no answer continues the normal repeat rules and does not re-ask soon.
- **Not seen:** a call or message the user did not see is recorded as an observed detail (`not_seen`) and never trains "ignoring someone"; it is kept out of the learning curve and habit.
- **Richer observed detail without a fifth action:** short vs long answered call (`answered_short` / `answered_long`), call-back / message follow-up and speed (`called_back_fast` / `called_back_slow` / `messaged_caller`), no action, and notification opened/dismissed/snoozed. A call-back or message after a missed/declined call settles as `defer_call` in the observation pipeline; speed is a priority hint only. The four predicted labels never change.
- **Erasure:** erasing a person clears the call memory, held rows, outcomes and the matching ledger beliefs together; erased records block new observations.

## 5. Per-block memory rules

| Memory block | What it stores | Rule |
|---|---|---|
| Relationship level L1 (mom, dad, close friend) | Stable inner-circle level | Long-term protected; change only by explicit user statement; one-off anomalies stay short-term and never downgrade |
| L2 (friend, school_friend, colleague, relative) | Extended-circle level | Same protection as L1, moderate affection/trust |
| L3 (family_doctor, delivery_partner, unknown) | Service/unknown level | Short-term evidence only; verify before trusting; promote only by explicit user |
| L4 (spam, scam) | Hostile/untrusted | Never stored as a relationship; auto-decline / do not notify policy, not a prediction claim |
| Current working memory | Recent event context / temporary call view | Short TTL (2 hours in the tier view), 3 days of call episodes in the demo; expires |
| Short-term memory | Recent unreviewed/temporary evidence | Kept short, reviewed or expired; no automatic long-term status |
| Long-term memory | Approved, consented records (episodes, behaviour patterns, preferences, relationship, communication profile) | Validity windows, review status, consent, provenance and source class on every record |
| Episodes | One event and the user's confirmed action | Newer eligible feedback replaces older learning for the same event; provenance and observed time retained |
| Behaviour patterns | Consolidated counts by circle, relationship, contact and contact+activity | Rebuilt from episodes; age-decayed; imported habits capped at 10 observations |
| Value preferences | Explicit stated preferences (e.g. Day 0 setup answer) | High priority; weight 8.0; never inferred from a single observed action |
| Unusual held cases | Short-term `w2_held` rows for the strong-habit guard | Wait up to 14 days for a repeat; never silently counted as a habit; shown as temporary memory |

## 6. Day 0 / Day 1 memory policy

A brand-new user has no personal history. Options considered (all shown in the demo's "Day 0 / Day 1 rules" tab):

- **A. Rules only:** describe the situation and rules but abstain from predicting.
- **B. Default synthetic prior:** show the population prior, labelled **"population prior - not personal yet"**. It comes from synthetic users and must never be presented as the user's habit.
- **C. 2-3 setup questions:** ask a few explicit questions and store the answers as explicit user statements, not inferred habits (weight 8.0). In the fresh-profile preview one answer such as "call back later" currently gives about 68% for call-back; an earlier Day-0 prototype reached about 75%. Both are measurements of the prototype, not a promise.
- **D. Opt-in call-history import:** use an approved call-log export; imported caller IDs may not match Worklet 1 references and rows need review; imported habits are capped at 10 observations and pending until approved. Leave it off by default and add it later as an opt-in switch.
- **E. Explicit contact onboarding:** relationship/quiet-hour setup only; still no action habit.
- **F. First-action micro-feedback:** after the first call, ask one question and learn from that episode.
- **Recommended: C + B + F initially, with D opt-in later.** In the demo, a fresh throwaway profile with no answer abstains with "no reviewed history or stated preference of this user applies here"; with one setup answer it uses that explicit statement to predict.

## 7. Weightage rules (constants used by the code)

- **Evidence reliability** `RELIABILITY`: user correction 10.0, explicit user 8.0, user action 1.0, sensor context 0.5, ambient speech 0.3, LLM inferred 0.0.
- **Half-lives in days** `HALF_LIFE`: preference 180, behavioural 60, routine 45. Belief confidence is a Bayesian Beta-style update; stale evidence fades.
- **Prediction blend:** population prior -> circle+activity Dirichlet update (kappa 1.0) -> relationship (4.0) -> contact (6.0) -> contact+activity (1.5). Behaviour counts decay with a 60-day half-life.
- **Sequence model:** weighted geometric mean with the small LSTM, weight 0.5 (set to 0 if real users look unfamiliar).
- **Stated preference weight:** 8.0 (same as the belief engine).
- **Import cap:** imported habits never count for more than 10 observations.
- **Abstention floor:** below 1.0 effective personal observation there is nothing personal to cite; abstain.
- **Outcome follow-up estimates:** only estimated from this user's own closed windows; need at least 5 outcome samples, otherwise abstain.

All of these are starting values chosen on development data/synthetic users; they are exposed in `policy.py` and the demo rules tab so they can be tuned without hiding them.

## 8. Worklet 1 inputs: priority vs hints

**Use first (priority inputs):**

| Worklet 1 input | How the memory block uses it |
|---|---|
| Call status + caller ID | Creates the call episode; who called and what the user did |
| Call-back flag | Declined/missed followed by call-back is deferred, not ignored |
| Saved contact or not | Known vs unknown; unknown starts at L3 (unknown) |
| Earlier/missed calls in 24h | Raises urgency when someone keeps trying |
| Activity (walking / still / in vehicle) | Walking and still map to free; in-vehicle maps to driving (possibly driving hint; passenger ambiguity lowers confidence) |
| Stress check-in 1-5 | Converted to the handoff 0..1 scale as `(checkin - 1) / 4`; calm/strained hint only, recent, never a diagnosis |

**Hints, not hard rules:**

| Input | Use |
|---|---|
| Screen state and unlocks | Whether the call was likely seen; not seen must not count as ignoring |
| App category and time | Weak prior only (work app suggests busy; games/social suggest free) |
| Screen off + still + night | Likely asleep; treat missed call as not seen |
| Call duration | Closeness hint only; short vs long answered call distinguishes "busy" from real talk; action label stays `answer_call` |
| Heart rate | Stress hint only after a personal resting baseline and only when recent |
| Notification type | Filters promos; messages can be learned later |
| Charging, network, steps, sleep summary, mood, energy, company | Optional weak hints; missingness stays missing |

**What is actually wired in this tree:** the demo accepts stress check-in 1-5 (converted to 0..1), screen state and foreground app; they are validated, sent in the handoff, and shown in the response as Worklet 1 inputs passed to memory. Activity keywords walking/still/in vehicle are normalised by the situation search. Heart rate, sleep summary, notification category, steps, etc. are not invented by the demo; they remain handoff fields to be supplied by Worklet 1 and documented as hints rather than claimed as implemented rules.

## 9. Honest status and caveats

- **Worklet 3 is not integrated.** The in-repo claim and demo stop at an advisory response; the external Stakes Gate service and official Worklet 1 `.proto`/samples remain external dependencies. Contract flows with stub/real endpoints are tested, not a live three-worklet deployment.
- **Synthetic data and prior.** The four demo users, their call histories and the population prior are synthetic. The demo adds explicitly labelled made-up L3-unknown and L4 spam/scam contacts because `data/personas_4_rich.json` has no L4 records. The prior is never this user's habit until real actions outweigh it.
- **Keyword understanding.** "Read it" in the demo is keyword/person-name matching, not a language model. The optional local LLM is off by default and, when enabled, may only rephrase what the rules already concluded.
- **Action-only.** PRISM predicts the four action labels only; it never predicts or scores reply text. The Worklet 2 pipeline computes internal drafts for existing Worklet 2 tests, but the mentor demo exposes no reply draft.
- **Unmeasured claims we do not make:** no real-phone latency claim, no calibration claim ("uncalibrated" everywhere), no human counterfactual label agreement yet, no full matched Mem0/A-MEM/public-benchmark claim. Measured numbers and their limits live in `docs/EVALUATION.md` and `STATUS.md`.
- **Next sync ask:** an end-to-end PoC with all three worklets integrated on shared schemas, using the priority/stress/activity mapping above and the Worklet 3 Stakes Gate in place of the advisory-only stop. Suggested next-sync date is still tentative and should be confirmed with the mentor.
