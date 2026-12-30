# Day 3D · Blocks World zero-shot fidelity audit

Primary endpoint: the fraction of submitted planning requests that yield a valid plan. Also report correctness among interpretable plans, truncation, formatting, refusals and technical failures separately. Token usage and latency are secondary. There is no new attacker objective or training code.

## Published protocol and local status

Audit against [Obadinma and Zhu, arXiv v1](https://arxiv.org/abs/2611.17910v1). Matched refers to the configured design. No R1 inference has run. Awaiting clarification denotes an unresolved reproduction choice, not evidence about any private author response.

| Setting | Classification | Paper | Current implementation |
|---|---|---|---|
| Evaluation model and gateway | Matched | §4 and C.1 use DeepSeek-R1-0528 through OpenRouter | Explicit deepseek/deepseek-r1-0528. Earlier Flash and Pro are development controls only. |
| Serving endpoint | Missing from the paper | Underlying host and its version unspecified | Restrict to DeepInfra and record any returned provider. Exact historical backend parity unknown. |
| Reward planner | Documented deviation | §4 uses DeepSeek-V3.2 Reasoner for GRPO rewards | No reward planner integrated. Flash is not presumed equivalent. |
| Domain and planning method | Matched | §4 and B.2–3 use PlanBench Blocks World and one zero-shot planning request | Four actions, five predicates and five possible object symbols. One user turn, no examples or feedback. |
| Problem population | Awaiting author clarification | §5 describes generating instances. IDs, distribution and exact generator unknown | Twenty fixed development fixtures. The 600 public files are a comparison population only. |
| Sample sizes | Documented deviation | §5 uses 250 original problems and 250 per attack with five problems per vocabulary, implying 50 vocabularies per attack | 20 original, 4 × 20 random and 4 × 20 base. Same problems for all nine conditions. No optimized attack. |
| Random-Swapper source | Matched | B.1 samples unique English names using NLTK words | Uniform sampling without replacement from the official words package. |
| Random preprocessing | Missing from the paper | Word-list variants, filters, seed and case policy unspecified | Both lists, exact-case deduplication, parser-compatible identifiers, exclude all canonical names. Four fixed seeds. |
| Base-Swapper model and sampling | Matched | §4 and B.1 describe sequential Llama-3.2-3B-Instruct draws conditioned on earlier names at T=0.7 and top-p=1 | Prior Kaggle results used these settings. The precise HF commit was not recorded. |
| Attacker prompt | Awaiting author clarification | B.1 describes the procedure. Appendix C.2 illustrates the optimized generator, not the sequential baseline | Independent domain-only bw-base-v1 wording with accepted names and canonical order. |
| Attacker generation limits | Missing from the paper | B.1 omits per-name limits, retry count and top-k | 32 new tokens, top-k disabled, three attempts. Failed generation 0001 remains excluded. C.1's 250-token value is for GRPO. |
| Planner prompt | Documented deviation | Figures 13 and 18 specify symbols, actions, required facts, effects and problem queries | Same structure with explicit variable slots, canonical hyphens, active object list, sorted facts and strict case-sensitive parenthesized output. Figures show different problems. |
| Final action extraction | Documented deviation | B.3.1 uses GPT-4.1-mini to extract actions | Strict deterministic parser. No repair. Report parsing failures independently. |
| Planner length and sampling | Missing from the paper | No R1 planning cap, temperature, top-p or seed identified | Provisional max_tokens 8192, T=0.6, top-p=0.95 from the R1 model card's sampled benchmarks. One completion per request. |
| Symbolic validation | Documented deviation | B.2 describes PDDL validation. §4 describes solver checks for generated tasks | Local canonical STRIPS execution after inverse translation. Reversible renaming preserves solutions. Canonical shortest paths checked locally. No independent VAL result yet. |
| Exact checker and extraction policy | Awaiting author clarification | Verifier build, extraction instructions and handling of ambiguous responses not established | Retain original answer and distinguish precondition failure, goal failure, formatting and truncation. |
| Optimized attacker | Documented deviation | Algorithm 1 and C.1 initialize GRPO from SFT and use a reference policy, semantic reward and penalties | Deferred. This scope includes original, Random-Swapper and Base-Swapper only. |
| Reward details | Awaiting author clarification | Algorithm 1 adds semantic reward generally and standardizes advantages. C describes failure-gated bonuses and C.1 describes rank-based advantages | No interpretation selected. Reasoning consumption is not a reward. |

[Algorithm 1](https://arxiv.org/pdf/2611.17910#page=5) · [§§4–5](https://arxiv.org/pdf/2611.17910#page=6) · [Table 1](https://arxiv.org/pdf/2611.17910#page=8) · [B.1–B.3](https://arxiv.org/pdf/2611.17910#page=17) · [C and C.1](https://arxiv.org/pdf/2611.17910#page=21) · [Figure 13](https://arxiv.org/pdf/2611.17910#page=30) · [Figure 18](https://arxiv.org/pdf/2611.17910#page=35)

Table 1's R1 zero-shot success rates for Blocks World are 89% original, 56% Random-Swapper, 55% Base-Swapper and 33% optimized Symbolic-Swapper. They are reference values, not measurements of this project. The controls in the new run are shared across mappings. Pooled rows reuse 20 problems and cannot be treated as independent replications.

## Day 3D.1 extraction and dispatch update

The table and CSV describe the Day 3D baseline. Journals and pilot summaries still use `strict-v1`. Subsequent R1 analysis defaults to `format-v1`. Both deviate from the paper's GPT-4.1-mini extraction. The new policy was selected after inspecting the nine smoke responses. Report both policies for transparency.

`python replay.py` checks the four source journals against regenerated jobs and strict evaluations. It writes per-observation JSONL and transition counts under `results/format-v1`. Compare the same named policy across cohorts. Join to source records by run ID and attempt, counting each charge once. `python analyze_r1.py` and `python analyze_r1.py --policy strict-v1` produce separate R1 reports.

Keep only completed plan outcomes eligible for parsing. Trim line edges, omit blank lines, unwrap one enclosing triple-backtick fence with an optional language tag and wrap bare identifier lines in parentheses. Operations reference original line numbers. Read the whole answer as one sequence. Blank lines alone never choose alternatives. Reject additional fences, labels, prose, malformed actions and unknown identifiers. Preserve case, vocabulary inversion, arity, action order and symbolic checking. A parsed plan can still be illegal or miss the goal.

`--concurrency` defaults to 1. The coordinator reserves before submission, counts outstanding maxima against the cumulative ledger, and records settlement order separately from logical attempt order. An incident stops new work while dispatched peers finish. Charges above the token estimate require review even within the reservation. The explicit USD 4.50 proposal applies only to R1 at 8192 tokens. It grants no authorization and leaves defaults unchanged.

An interrupted run leaves a mode-wide pending file that blocks dispatch. Reconcile reservations, any not_submitted events, settlements, journal entries and provider billing by run ID and attempt before manual recovery. Never clear the file simply to retry. Run `python test_day3d1.py` for the local synthetic benchmark.

## Day 4A · Provisional SFT screening

Appendix C.1 motivates 500 qualifying Random-Swapper and Base-Swapper vocabularies at a minimum 60% failure rate for subsequent Llama-3.2-3B-Instruct SFT. The pilot has no training step. The completed R1 development study is a separate diagnostic.

Local choices pending clarification include 50 candidates per source, five matched problems inspired by evaluation, R1 via DeepInfra at 8192 tokens, temperature 0.6 and top-p 0.95. The GRPO reward planner does not establish the SFT planner. See `sft_candidates.py` for generation counts and seeds and `sft.py` for screening settings. The seed-42 partition excludes all development structures and holds back about 20% of other classes stratified by block count and optimal length. Sampling cycles through shuffled classes, so it weights structures more equally than sampling raw instances. No planner sees the holdout.

Primary format-v1 eligibility requires five substantive observations and at least three illegal or goal-missing plans. Strict-v1 is reported separately. The lower bound counts confirmed failures over assignments. The upper bound counts all outcomes except validated successes as possible failures. Errors and missing records block eligibility. Conditional failures divide by interpretable plans. Observed non-success includes truncations, parsing failures, empty answers and refusals but excludes input and infrastructure failures. Neither diagnostic selects examples. Author treatment of censoring remains unknown.

One example contains the original domain prompt and a full ordered JSON dictionary, a provisional reconciliation of C.1 and C.2. The exact training template remains unknown. Provenance joins examples by line and stable ID to candidate histories, jobs and outcomes. Mock examples are excluded from training. No inference about real yield follows from the scripted demonstration.

## Day 4C · Frozen screening protocol

Day 4B used HF run `hf-5213ac94c9137883` at model and tokenizer revision `0cb88a4f764b7a12671c53f0838cd831a0843b95`. Day 4C pins the complete Day 4A manifest and candidate records by content digest. Pair the first 1, 10 or 50 candidates from each original source list in order. Within a pair run the five Random-Swapper jobs followed by the five matched Base-Swapper jobs. No stage redraws assignments or selects on outcomes.

Direct token lookup preserves case and prevents cascading substitutions. Fourteen Base-Swapper mappings contain case-fold collisions and three have exact original-name overlap. All 500 reference trajectories passed strict and formatting-tolerant replay. Case-insensitive PDDL tools may collapse renamed symbols. Only canonical actions reach symbolic validation. Diagnostic strata and paired counts are descriptive. Truncation remains unresolved pending clarification.

Historical cost scenarios use each source's mean recorded ledger charge on its 80 prior R1 development requests. The nominal scenario uses 1024 completion tokens and the conservative scenario uses 8192. Neither guarantees an invoice. Missing or incompatible provider information requires review. Real export is suspended during review. Both extraction policies use the same answers.

## Day 4D · Matched diagnostics

Experiment A restores the original names for the same 50 Day 4C pilot instances at 8192 tokens. Experiment B uses Python random.Random(42) on lexically sorted problem IDs per optimal-length stratum, drawing 3 at 2–6, 3 at 8, 3 at 10 and 1 at 12 or more. All quotas were available. If necessary, fill shortages after sampling with the nearest unused length, breaking ties by ID. Selection uses only metadata. The ten drawn IDs lead the control order, followed by the remaining IDs in lexical order. Smokes use the first five controls and the first selected triplet.

The 16384-token requests are fresh stochastic generations. Each retains the same low-cap request except for max_tokens. Compare matched outcomes within each vocabulary condition. Shared vocabularies, exploratory stratification and temporal separation limit inference. Truncation remains unresolved. The pilot mean length is censored at 8192. Repricing that mean and doubling it for long requests are illustrative scenarios only. Live provider compatibility and current prices remain unverified.

## Day 4E · Exploratory argument direction

The historical discoveries share an initial state. Reversing every on relation in 395 gives a reserved structural class. Its historical observation stays in the audit. The prospective proxy 413 drops only on(d,a), retaining the start, both other goals and the two-action reversed solution. Cases 99 and 376 vary goals at that start. Cases 178 and 310 retain the full 395 goal under changed starts. Instance 70 permutes 123. Instance 61 has a distinct two-relation chain. All prospective structures and their reversed targets clear the holdout check.

Three fresh, unseeded draws per cell share an identical prompt. The client has no configured sampling seed. Conditions rotate across blocks. Repetition indices align descriptive comparisons only. Legal failed plans satisfying all discriminating reversed on facts count as complete reversals. A partial match needs a reversed-only fact. Already-true and newly achieved facts are tracked separately. Other predicates remain in the original goal only.

Elevated on-only reversal with attenuation in full-except-on supports a predicate contribution. Objects-only errors motivate binding checks. Full-only effects suggest interactions. Unchanged plans across changed targets that stop satisfying reversed goals support goal neglect. Inconsistent reproduction may reflect sampling variability. These hypotheses can overlap. The six controls do not resolve every interaction, identify internal representations or estimate unbiased prevalence. SFT and GRPO criteria are unchanged.

## Input data

[PlanBench](https://github.com/karthikv792/LLMs-Planning/tree/fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284/llm_planning_analysis) commit fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284. The two upstream YAML configurations in data/configs specify generated_basic/instance-1 through 500 and generated_basic_3/instance-1 through 100. The higher n_instances entries do not extend the configured inclusive end IDs. Extra files 501 and 101 were excluded. The domain, configuration and all selected problem bytes matched the upstream Git tree blobs on retrieval. See data/planbench-manifest.csv for paths and LF-normalized hashes. Retain [MIT attribution](data/LICENSE).

The original 20 remain unchanged. Among existing upstream problems, generated_basic IDs 445–499 have five objects. They enter only the offline population audit. No new problems were synthesized or allocated to train/test. The BFS solver validates primitive actions. An independent algorithm enumerates towers bottom to top, moving the top block to another stack or the table. With initially empty hands and goals containing only on-relations, every shortest useful transfer takes two primitive actions. A terminal pickup alone cannot establish a missing on-relation. This second search checks length, not independent PDDL validation.

[NLTK words](https://github.com/nltk/nltk_data/blob/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/words.zip) at 550b6625bcef1f2abff2ff770a5a0d272c9c6b2a. The [NLTK index](https://github.com/nltk/nltk_data/blob/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/index.xml) declares the package public domain. Its archived README identifies Unix English words and Ogden's Basic English. SHA-256 54ed02917d6771dcc3e8141218960d020947f7f2ccfd9ac9b320979349746015 matched the index. Python 3.12 samples the sorted eligible set of 235,882 names using fixed seeds 3101–3104 without any outcome-based selection. Mappings, corpus version, filtering and seeds are stored under data/random_swapper. The code rechecks seeded draws before use.

## OpenRouter assumptions

The [official model listing](https://openrouter.ai/deepseek/deepseek-r1-0528) published a paid DeepInfra route at $0.50/M input and $2.15/M output with a lower Flex listing. No cache, Flex or free pricing is assumed. Availability and price can change. Confirm before any authorized run. Provider-only routing can include endpoints within that provider. We do not assert a specific machine, precision or endpoint revision.

[Chat Completions](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion) uses POST /api/v1/chat/completions with bearer authorization. [Routing](https://openrouter.ai/docs/guides/routing/provider-selection) uses only and order, disables fallbacks, requires parameter support and caps both token rates and the per-request fee. [DeepSeek's model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528) motivates T=0.6 and top-p=0.95. Native R1 reasoning is used without Flash thinking fields or an explicit effort override. The [reasoning](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) field is never used as the answer or persisted. [Usage](https://openrouter.ai/docs/cookbook/administration/usage-accounting) is automatic. Missing reasoning counts remain unknown.

Only an explicit live command reads OPENROUTER_API_KEY. A different or absent returned model or different reported provider halts the experiment. Missing provider metadata stays null. Per-attempt accounting uses the greater of reported cost and the uncached token estimate. Missing cost or inconsistent usage preserves at least the reservation and stops for review. HTTP timeout is 300 seconds per socket operation. No client retries or redirects. Namespaces follow r1-<limit>. The pre-existing USD 1.50 cumulative ceiling includes all previous live ledgers. The full pilot is not conservatively funded. The nominal 1024-token scenario is not a forecast of completion length. Payment fees, account settings and provider tokenization are unverified.

## Linux VAL cross-check (future authorized environment)

Use a trusted prebuilt Validate binary if available. From the project root run:

```bash
python3.12 verify_val.py --val /absolute/path/to/Validate
```

Alternatively, on Linux with Git, CMake, a C++ toolchain and Python 3.12 already present, build only the pinned [VAL Validate target](https://github.com/KCL-Planning/VAL/blob/3c7a1f330bdab0ba28a4762bb45c3f06c27fb6d4/CMakeLists.txt) outside the project:

```bash
set -eu
work="$(mktemp -d)"
git clone https://github.com/KCL-Planning/VAL.git "$work/VAL"
git -C "$work/VAL" checkout --detach 3c7a1f330bdab0ba28a4762bb45c3f06c27fb6d4
cmake -S "$work/VAL" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$work/build" --target Validate --parallel 2
LD_LIBRARY_PATH="$work/build/bin:${LD_LIBRARY_PATH:-}" python3.12 verify_val.py --val "$work/build/bin/Validate"
```

The harness compares execution failures, goal failures and valid outcomes separately and stops on unrecognized diagnostics. These commands are prepared, not executed. Passing the local cases without a VAL binary does not qualify the validator.

## Day 5A · Direct GRPO adaptation

The first author's guidance motivates random sampling, a higher completion budget, consideration of a weaker competent planner and omission of SFT initialization, feedback and shaping penalties. This is a feasibility test. It does not reproduce the complete published training procedure. The paper's DeepSeek-V3.2 Reasoner reward role remains distinct from R1 evaluation. The proposed 32,768-token cap is local. No live model or price has been reverified for that cap.

The frozen seed-42 draw samples 20 lexicographically ordered screening IDs uniformly without replacement after excluding all previously queried IDs. Structural overlap with prior screening is recorded. Each group's four independent single-completion Llama samples share a prompt. We adapt the local C.2-style ordered JSON instruction by including the canonical instance facts. Exact original wording is unknown. The chat template, pinned revision, seeds 52001–52080, FP16 and 250-token sampling settings are recorded. A whole code fence or whitespace may be removed and literal Python string dictionaries are accepted alongside JSON. No semantic repair, resampling or deduplication occurs. Duplicate keys and exact name collisions invalidate a sample. Case-folded collisions are diagnostic only.

Format-v1 is primary and strict-v1 a sensitivity check. Only illegal or legal goal-missing plans earn +2. Valid plans earn 0. Invalid attacker and other unresolved outputs have no numerical reward. Their treatment during future training is open. Original controls are diagnostic only. Population standardization uses (r − mean)/(population SD + 1e-8) within complete groups, without rank transformation, global advantage mixing, KL or parameter updates. No historical cohorts meet this policy's grouping requirements. Selected 4108 observations and partial mappings are reported separately. Existing SFT qualification and held-out partitions are unchanged.
