# Aletheia results review: root causes and proposed improvements

*2026-12-14. Read-only review: no code changed, no training run, evaluation criteria
unchanged. Evidence comes from four read-only code audits and a literature search.*

Tags used throughout:

- **[E]**: backed by code or artifact evidence.
- **[H]**: a hypothesis that still needs an experiment.

## Read this first: three findings that change the targets

1. **[E] Two of the template "baselines" are the metric's own ceiling.**
   - `focal_entity.id` is required for every test case (3,192 of 3,192), but Method A only
     emits it as an ENTITY claim with no field attached. Coverage can therefore never count
     it (`silver/claim_extraction.py:368`, `eval/layer2_faithfulness.py:189–199`).
   - That caps coverage at about **0.855** for every system. B1's 0.8525 already sits on
     the cap in 8 of 9 typologies.
   - With precision at 1.0, Fact F1 is capped at about **0.92**, which is exactly B1's value.
   - Beating the template on coverage or F1 is impossible under the frozen v1 instrument.
     The meaningful target is the real gap between S1 and the template: 0.770 vs 0.853
     coverage.
2. **[E] The 90.3% H9 figure is a property of the corpus, not of any model.**
   - The four exculpatory fields are in no typology's salience list
     (`vocab_v1.yaml:331–389`).
   - No template renders `focal_is_illicit` or the licit-counterparty count, and the
     template mentions `burst_detected` only when a burst was detected (`templates.py:43`).
   - Two predicates apply to about 85% of cases each, and the denominator is all narratives.
   - Every system trained on Bronze inherits the same omissions, which is why H9 is 0.903
     on the same cases for B1, B2, S1 and A1.
3. **[E] The sprint Gate 8 verdict has almost no statistical power.**
   - Each sprint arm logged one probe at step 25, on 10 cases (about 195 claims), with a
     tolerance of 0.02, which is about 4 claims.
   - `compare_arms` reads only the final rows of each history (`callbacks.py:524–533`).
   - The full-regime pilot artifact cited in RESULTS §4.9 is not in the local tree. It may
     still be on the GPU hosts; that has not been checked.
   - "Indistinguishable at all three seeds" (RESULTS §4.11.1 and the paper draft) is true
     under the registered rule. It is weak evidence and needs a stated caveat.
   - The statement that the gate stayed "close to its initial value" rests on one example
     per run (`per_device_batch 1`).

---

## 1. Graph encoder

**Task as implemented [E]:** case-level suspicious/not, on a balanced test split with
**15.9% prevalence** (PHASE_LOG:1359). The realistic stream at 7.3% prevalence was never
measured (RESULTS:815).

### Root causes

| Finding | Status | Evidence |
|---|---|---|
| Rankings reflect shared default hyperparameters, not capacity. All arms use AdamW 1e-3 and focal loss, with no hyperparameter search. | E | `configs/training/encoder.yaml`; the search was deferred in PHASE_LOG |
| The headline numbers have drifted. GATv2 went from 0.872 (Aug) to 0.857 (Oct replication). The seed-42 gate row (0.8865 vs 0.8376) has no artifact; the local seed 42 shows 0.851 vs 0.790. | E | `encoder_report.json`; PROGRESS:224–235 |
| In the replication, the graph transformer significantly beats GATv2 (−0.038, excluding zero at every seed). RESULTS §4.5 still says "not significant". | E | DECISIONS:3386–3410 |
| The "message passing is worth +0.07" claim actually measures edge attributes. With edge attributes zeroed, GATv2 (0.758) falls below the MLP (0.802). The MLP also receives Laplacian and random-walk positional encodings, so it is not blind to topology. | E | `base.py:289–302`; `arms.py` |
| GCN and GraphSAGE ignore `edge_attr`, so comparing against them confounds architecture with input. | E | `arms.py` |
| GIN and the graph transformer beat GATv2 because of the aggregator. GATv2's softmax aggregation is a weighted mean that cannot count neighbours; GIN's sum aggregation can (Xu et al. 2019, [arXiv:1810.00826](https://arxiv.org/abs/1810.00826); PNA, Corso et al. 2020, [arXiv:2004.05718](https://arxiv.org/abs/2004.05718)). Fan-in and fan-out are counting patterns. The transformer's global attention plus virtual node reaches 2–3-hop motifs such as scatter-gather and cycles. | H | Theory-backed, untested here |
| Standard message passing cannot identify directed multigraph patterns. Egressy et al. (AAAI 2024, AMLworld) prove that reverse message passing, port numbering and ego IDs are required, and show large gains. This matches the probe: `stack` and `random` are unrecoverable, and structural macro-F1 is 0.31 against a 0.14 chance level. | H, literature-backed | [arXiv:2306.11586](https://arxiv.org/abs/2306.11586); `analysis/gatv2_seed42.json` |

### Proposed changes

| Change | Justification | Expected impact | Cost | Complexity | Risk |
|---|---|---|---|---|---|
| E1. Equal-budget hyperparameter search per arm (e.g. 20 trials each on validation AUC-PR), then 5 seeds | Dodge et al. 2019, "Show your work" ([arXiv:1909.03004](https://arxiv.org/abs/1909.03004)) | Rankings become interpretable; ±0.01–0.03 per arm [H] | ~10–30 A4000 GPU-hours [H] | Low | Val has no fan-in, gather-scatter or scatter-gather cases, so selection is blind to them |
| E2. GATv2 with reverse message passing, port numbering and ego IDs (Egressy-style), plus a sum or degree-scaler aggregator | Fixes the aggregator and identifiability limits | Largest likely encoder gain; mostly structural macro-F1, with a smaller AUC-PR gain [H] | Same as one arm sweep | Medium | Changes the encoder that `model_signal` and Phase 8 read; needs a new version and a DECISIONS entry |
| E3. Honest controls: MLP without positional encodings; GCN and SAGE given edge features | Separates topology from edge attributes | Corrects the paper's claim; no metric gain | Low | Low | None |
| E4. Report AUC-PR on the realistic 7.3% stream, plus precision at a fixed review budget | The balanced 15.9% split is not an operating point | Scientific validity | CPU-minutes | Low | None |
| E5. Decide whether the transformer becomes primary under D-064's own rule | The replication triggers it | — | — | Low | Every downstream generator reads GATv2 |

**Validation:**

- Paired, seed-matched case-bootstrap comparisons with Holm correction.
- An ablation grid of {aggregator: mean-attention, sum} × {reverse message passing} ×
  {ports} × {ego IDs}.
- Per-typology recall on test.
- The probe at 5 seeds with confidence intervals.

**View:** this is low priority for the paper. Better encoder AUC-PR matters only if the
generator uses the graph, and Section 3 shows it currently doesn't.

---

## 2. Narrative generation

### Zero-Hallucination Rate (S1 0.980 full regime; 0.897 sprint)

- **[E] Where the failures come from:** numeric (H2 rate 0.019) and temporal (H3 0.038)
  findings, from greedy copying of digits and dates through tokenisation. Sprint arms,
  trained on 15% of the data for 49 steps, are about 8 points worse than full-regime arms.
- **[E] The training schedule is broken.** `_total_steps` = epochs × stage sizes, but each
  stage makes one pass (`train.py:505–516`). The cosine schedule is sized for three passes
  while one runs, so the learning rate never decays below about 0.75× peak [H on the exact
  factor].
- **[E] The instrument both misses errors and invents them:**
  - It misses negations (see below).
  - In audits, 72 of 97 B3h contradictions were artifacts of the cue rules, 63 of them from
    typology substring matching with no negation test (`deterministic.py:697–742`).
  - The greedy `_CUR` regex absorbs trailing words (110 S1 matches, 0 for B7).

| Solution | Justification | Impact | Cost | Risk |
|---|---|---|---|---|
| N1. Delexicalised generation: the model emits slot tokens such as `[TOTAL_AMOUNT]` and values are filled deterministically from the record. Reported as a **new row**. | Classic data-to-text faithfulness method (Dušek et al. 2020, [arXiv:1901.07931](https://arxiv.org/abs/1901.07931)) | Numeric and temporal hallucination near zero by construction; remaining errors become binding errors (wrong slot) [H] | One arm (~3 GPU-hours sprint) | Must not replace S1: it measures a different system |
| N2. Run A5 (guarded decoding), already built, as its own registered row | Uses the checker at inference | ZHR up, with abstentions [H] | Decode ×4 candidates | Same checker as the metric (circularity; see Section 4) |
| N3. Fix the schedule, then train 3 epochs at full regime | Bug fix plus budget | Unknown, probably small [H] | About 6.7× sprint by case count [inferred], roughly 19 GPU-hours per arm per seed | Breaks comparability with existing rows unless every arm is rerun |
| N4. Constrained decoding: numbers and dates only from the record's value set | Lexically constrained decoding | Like N1, but keeps the model's own wording | Medium engineering | Format variants of the same value need canonicalising |

### Fact coverage 0.770 and Fact F1 0.862

- **[E] Coverage:**
  - About 0.145 of the 0.230 shortfall is the uncoverable `focal_entity.id` described at
    the top.
  - Bipartite "density" phrases produce field-less QUALITATIVE claims, which count 0 for
    coverage (37 of 174 bipartite cases).
  - UNVERIFIABLE claims count as covered (`layer2:320–325`).
- **[E] F1** is computed from these same pieces, so it inherits both ceilings.
- **The real gap** is S1 0.770 vs template 0.853, about 0.08 [E]. Which fields S1 drops is
  **not measured**: `per_case.jsonl` has `claims: null`.

| Solution | Notes |
|---|---|
| C1. A versioned instrument v1.1 reported **alongside** frozen v1: bind the focal ID to its field and give density phrases a field | Adds an instrument version, does not change v1; v1 stays the headline unless a DECISIONS entry says otherwise. CPU only. |
| C2. Per-field drop analysis for S1, A1 and B7 (persist claims per case) | Tells us whether the model drops counts, amounts or roles. CPU only. |
| C3. Content planning: generate the list of fields to mention first, then the text (Puduppully et al. 2019, [arXiv:1809.00582](https://arxiv.org/abs/1809.00582)), or N1 with a slot plan | Targets the omission behaviour directly [H] |

### Exculpatory omission (H9) 0.903

- **[E] Root cause:** the training corpus never states the exculpatory facts (see the top
  of this document).
- **[E] Measurement problems:**
  - The denominator is all narratives, so H9 mixes how often a case has exculpatory facts
    with how often a narrative omits them.
  - Any mention, even a contradicted one, suppresses H9 (`taxonomy_scorer.py:301`).
  - The code's definition differs from `hallucination_taxonomy.md`, which adds annotator
    materiality.
  - CLAUDE.md's figure (92%, full corpus) and the test split (90.3%) differ.

| Solution | Impact | Cost | Risk |
|---|---|---|---|
| X1. Bronze-v2 template with a disclosure sentence: focal account unlabelled, licit-counterparty count, no burst. New corpus version and a new B1′ row; the facts schema is untouched because the fields already exist. | B1′ H9 near 0 by construction. Trained models move toward it only if retrained [H]. | Bronze build ~90 s, harness, retrain | Invariant 20: regenerating Bronze would push `gnn_risk_score` into the serialisation. A filtered serialiser must handle this first. |
| X2. Report H9 conditional on applicable cases, require the mention to be SUPPORTED, and break it down per predicate (v1.1 view) | Makes H9 able to rank systems | CPU | None |
| X3. A deterministic disclosure appended to model output | Cuts H9 immediately | Trivial | Special-cases the output rather than learning the behaviour. Only acceptable as a separately labelled system. |

### Graph-only generation (S2) ZHR 0

- **[E] The task is impossible as specified.** S2's prompt contains no identifiers, amounts
  or timestamps, yet the Bronze targets need them: 97 of 100 contain dates and 69 contain
  amounts.
- **[E] Every narrative fails H1** (100%), and the H1 check cannot return UNVERIFIABLE
  (`checkers.py:708–733`).
- **[E] CER excludes H1,** so S2's CER is 0.000. That figure is misleading.
- **What this means:** S2's ZHR 0 is not evidence that graph tokens carry nothing. It is a
  mis-specified arm.
- **Fix, without changing v1:**
  - **S2′:** graph plus the entity/value inventory, but no derived structural facts.
  - **Or** report S2 only on structural claims (precision over structure fields) as a
    labelled diagnostic.
- **Effort:** one sprint arm; low complexity.

### Undetected negation errors

- **[E] Method A does not skip negated statements.** RESULTS:735 says negated statements
  produce no claim. For typologies that is false: `_typology_claims` is a substring match
  with no negation test.
- **[E] The D-123 sweep is narrow:**
  - `_NEG_FLAGGED` requires the word "transactions", so it misses "not flagged" and "no
    illicit activity".
  - `_NEG_TYPOLOGY` has a false positive on "no typology-level claim".
- **[E] The generation-side cause:** Bronze uses "no flagged transactions" in 6,693
  narratives, always correctly (n_illicit = 0). Models reproduce the phrase when
  n_illicit ≥ 1, including B7 at every seed. The model learned the phrase without its
  condition.
- **Fixes:**
  - A negation-scope-aware Method A v1.1, reported as a sensitivity analysis, with the scope
    fixed in advance.
  - An adjudicated negation test set (at least 100 positives and 100 clean controls).
  - On the training side, contrastive pairs: the same template with n_illicit = 0 and with
    n_illicit ≥ 1 [H].

---

## 3. Graph conditioning: why S1 doesn't beat B7 or A1

| Root cause | Status | Evidence |
|---|---|---|
| **The graph is redundant by construction.** Bronze targets are a deterministic function of the serialised facts that S1 also receives, so ignoring the graph is the loss-optimal policy. Sprint single-example losses: B7 0.083 < S1 0.099 < A1 0.126. | E (design), H (mechanism) | Prompt construction (`prompts.py`); CLEGR shows text-solvable benchmarks don't need the graph ([arXiv:2508.20583](https://arxiv.org/abs/2508.20583)) |
| **On the full test, the correct graph beats a wrong graph, and both trail no graph.** S1 beats A1 on ZHR with confidence intervals excluding zero at both matched seeds (−0.0075, −0.0069). B7 vs S1 changes sign. The shuffled graph acts as a **distractor**; the correct graph adds roughly nothing. | E | RESULTS §4.10 |
| **No projector-alignment stage.** Training uses `mixed` and `silver_only` stages only, with no LLaVA-style stage 1 that trains the projector against a frozen LM on a graph-only target. | E (configs) | LLaVA ([arXiv:2304.08485](https://arxiv.org/abs/2304.08485)) |
| **Token collapse.** G-Retriever-style graph tokens become nearly identical across inputs and act as a generic soft prompt. | H; not measured here | [arXiv:2610.31572](https://arxiv.org/abs/2610.31572) |
| **Little structure to carry.** The pooled-token probe reaches macro-F1 0.31. | E | Section 1 |
| **Diagnostic bugs.** The attention baseline ignores the causal mask (`diagnostics.py:147,166`); the corrected S1 lift is 0.042. The shuffle statistics are never logged, so the "zero fixed points" check is vacuous at batch size 1. Singletons pass through unshuffled (`control.py:257–278`). `modules_to_save` is never applied. | E | Generator audit |

### Proposed experiments, most informative first

1. **G1, information-necessity design:**
   - Arm S3 gets the graph plus text with the structural fields removed; identifiers and
     amounts stay.
   - Controls: B7′, the same text with no graph, and A1′, the same text with a shuffled
     graph.
   - This is the scientifically meaningful test: can graph tokens convey structure when they
     have to?
   - Primary metric: precision and coverage on structure fields.
   - Cost: 3 sprint arms × 3 seeds, about 26 A4000 GPU-hours (from the measured 2.9 h per
     arm).
2. **G2, two-stage training:** first train only the projector, against a frozen LM, to
   generate the structural-fact sentence from the graph; then run joint training. Ablation:
   with and without stage 1.
3. **G3, objectives that force use:**
   - Modality dropout of text fields.
   - An auxiliary margin loss on log p(y | G) − log p(y | G_shuffled).
   - Contrastive decoding against a null or shuffled graph (VCD,
     [arXiv:2311.16922](https://arxiv.org/abs/2311.16922); CFG for LMs,
     [arXiv:2306.17806](https://arxiv.org/abs/2306.17806)).
   - Risk: an auxiliary loss can teach the model to show sensitivity to the graph without
     using it for anything useful, so G1's structure metric must remain the judge.
4. **G4, other ways to represent the graph:**
   - Per-node tokens (LLaGA-style) instead of 16 pooled tokens.
   - Gated cross-attention with a tanh gate initialised at 0 (Flamingo,
     [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)).
   - **A graph-as-text baseline (edge list).** It is mandatory:
     [arXiv:2511.16767](https://arxiv.org/abs/2511.16767) finds structure encodings often
     fail to beat text.
5. **G5, diagnostics before any new training (CPU or one decode):**
   - Token-collapse metrics: cross-input cosine similarity and variance of the soft tokens.
   - The causal-masked attention baseline.
   - The log-likelihood change on structure claims when the graph is swapped, measured on at
     least 200 cases rather than 10.
   - Persisted shuffle statistics.
6. **Gate 8 power:** keep the registered rule unchanged and add a test-set paired bootstrap
   as the evidential analysis. Re-scoring existing generations needs no new GPU runs.

---

## 4. Dataset and evaluation reliability

### Silver 94% discard

- **[E] No discard was caused by a contradicted fact.**
  - All 282 discards fail the salience gate.
  - 179 of them also exceed the unverifiable budget.
  - 103 fail salience only.
  - Repairs recovered 13 of 295 failed drafts.
- **[E] The gates are effectively all-or-nothing.** The 0.95 salience threshold allows no
  misses for narratives with 19 or fewer required fields. With a 5% unverifiable budget, one
  unverifiable claim fails any narrative of up to 19 claims.
- **[E] Surface-form alignment produces much of the failure.**
  - The 534 logged additions include 359 decimals and 49 timestamps.
  - When a teacher writes a more precise decimal than Bronze's rounded value, or an ISO `T`
    timestamp, the value doesn't bind to its slot. One correct value then trips both gates
    (`claim_extraction.py:452–490`).
  - This is the same trap as D-054.
- **[H] Whether these values are correct:** the teacher sees the full record, so many of the
  359 decimals are probably correct values. This needs a replay against the record.
- **Missing logs [E]:** dropped-field identities and per-attempt verdicts are never logged.

| Fix | Impact | Cost |
|---|---|---|
| S-a. Replay `verify_rewrite` over cached attempts with value-normalised matching (the checker's tolerance policy), reported next to the frozen verifier | Splits teacher error from instrument error | CPU, no API spend |
| S-b. Log the dropped fields and each attempt's verdicts; name the dropped field in the repair prompt | Better repair yield [H] | Low |
| S-c. Tell the teacher to copy values verbatim in Bronze's spelling | Cheapest fix for the surface-form problem [H] | Needs teacher calls (spend approval) |
| S-d. Independent adjudication of about 50 discards | Ground truth for the discard log | Human time |

### Method A/B κ 0.079

- **[E] Most of the low κ comes from the sample, not from disagreement.**
  - Observed agreement is 0.771 against a chance level of 0.751, which is the κ prevalence
    paradox: Method A labels 868 claims supported and only 18 contradicted.
  - Only 16% of Method A's claims are matched to a Method B claim (span F1 0.154), so 84%
    are never compared.
- **[E] Real disagreement exists:** Method B downgrades 22% of Method A's supported claims.
  On B1, 13 of 52 contradictions are judge errors and 29 are ordinary-language binding gaps.
- **[E] Same model family throughout:** Haiku 5.5 is the Silver teacher, the Method B judge,
  the B3h generator and the author of the audit ledgers.

**Fixes:**

- Report PABAK or Gwet's AC1 and per-class agreement alongside κ.
- Add a shared-segmentation run (Method B judges Method A's spans) next to the independent
  run, to separate segmentation from verdict.
- Use a stratified sample enriched for contradicted claims (at least 150 per class).
- Use a judge from a different family.
- Report narrative-level pass/fail agreement, which is the decision that matters.
- Use human adjudication as the reference, then report each method's precision and recall
  instead of their mutual κ (Wanner et al. 2024 on claim decomposition,
  [arXiv:2403.11903](https://arxiv.org/abs/2403.11903)).

### Where each failure originates

| Problem | Model | Dataset/task | Evaluation |
|---|---|---|---|
| ZHR | ● (digits, dates, phrases copied without their conditions) | ◐ (Bronze phrasing) | ◐ (missed negations, cue false positives) |
| Coverage / F1 | ◐ (≈0.08 real gap) | | ● (ceiling 0.855 / 0.92) |
| H9 | | ● | ◐ (denominator, any-verdict mention) |
| S2 ZHR 0 | | ● (impossible target) | ◐ (CER excludes H1) |
| Graph unused | ◐ (no alignment stage, schedule bug) | ● (redundant input) | ◐ (underpowered probe) |
| Silver 94% | ◐ (103 genuine omissions?) | | ● (surface alignment, all-or-nothing gates) |
| κ 0.079 | | | ● (segmentation, prevalence, same model family) |

● = main cause, ◐ = contributing cause.

---

## 5. Prioritised roadmap

| Priority | Work | Compute | Unblocks |
|---|---|---|---|
| **P0, CPU only, about 1–2 days** | **Doc corrections:** RESULTS §4.5 (transformer significance), probe 0.33 → 0.31, the unbacked seed-42 gate row, the sprint Gate 8 caveat, the missing pilot artifact. | None | Honest baseline |
| | **Bug fixes:** schedule horizon, causal attention baseline, shuffle stats, `modules_to_save`, the `compare_arms` final-row-only read. | None | Reliable diagnostics |
| | **Instrument v1.1 as a parallel report, never replacing v1:** focal ID binding, density field, negation scope, conditional H9, coverage/F1 ceilings reported. | None | Meaningful targets |
| | **Analyses on existing data:** per-field coverage, Silver verifier replay, κ redesign, test-set bootstrap for Gate 8. | None | — |
| **P1, CPU plus a little GPU** | Bronze-v2 disclosure template (B1′) for H9; the token-collapse and graph-swap likelihood diagnostics (G5); fair encoder search plus Egressy adaptations and the realistic stream (E1–E4). | ~1–2 days of A4000 time | Encoder decision; size of the H9 fix |
| **P2, GPU** | G1 information-necessity design (S3, B7′, A1′) with G2 two-stage training. Delexicalised arm N1. Guarded A5. S2′. | ~3–5 days of A4000 time across both hosts | The central scientific question: can graph tokens carry structure? |
| **P3, needs people or credentials** | Silver rebuilt with the fixed verifier and the registered teachers; S1 retrained on Bronze-v2 plus Silver; Gold, human study, Elliptic2. | API spend, ethics approval | Final paper claims |

### Open decisions before anything runs

1. Approve the instrument v1.1 approach: a versioned parallel report, with frozen v1 kept as
   the headline.
2. Bronze-v2 means a new corpus version, which needs a DECISIONS entry and must handle
   invariant 20.
3. Whether to log the P0 documentation corrections against the sprint Gate 8 statements now.
4. The P2 GPU budget.
