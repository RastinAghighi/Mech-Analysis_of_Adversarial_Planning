# Mechanistic Analysis of Adversarial LLM Planning

Day 1 runs a paired Blocks World evaluation offline with handwritten plans. Python 3.12 is the only requirement. No credentials, model weights, packages or network access are needed to run it.

## Run in Windows PowerShell

```powershell
Set-Location C:\Dev\Mechanistic-Analysis-of-Adversarial_LLM-Planning
python evaluate.py
python -m unittest -v
```

The demo prints the source problem, both prompts, synthetic dictionary, plans and canonical trajectories. It fails if either solution is invalid, the trajectories differ, or the negative control does not fail at step 2. See [the captured run](results/demo.txt) after running `python evaluate.py | Set-Content -Encoding utf8 results/demo.txt` in an existing results directory. Generated results are ignored by Git.

## Data provenance

The 20 problems are development fixtures only. No training or evaluation split has been selected. Source is [PlanBench / LLMs-Planning](https://github.com/karthikv792/LLMs-Planning/tree/fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284/llm_planning_analysis/instances/blocksworld) at commit `fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284`. Local `data/` mirrors the following files under upstream `llm_planning_analysis/instances/blocksworld/` without modification.

| Relative file | Selection |
| --- | --- |
| generated_domain.pddl | Four-operator STRIPS domain |
| generated_basic_3/instance-N.pddl | Three blocks, N = 1 through 10 |
| generated_basic/instance-N.pddl | Four blocks, N = 1 through 10 |

The ID is the collection and filename stem, for example `generated_basic/instance-1`. PDDL problem names alone repeat. The upstream root [LICENSE](data/LICENSE) is included unchanged. Copyright (c) 2024 Valmeekam Karthik, MIT. Retain this notice and license with copies. All 22 files were checked against the upstream Git blob IDs at retrieval.

## How it works

- `blocksworld.py` reads the pinned domain directly. It supports only the trusted fixture syntax, positive conjunctive goals and four STRIPS operators. Each step grounds the parameters, checks all preconditions, removes negative effects and adds positive effects. All goals must hold after the last action. Extra legal moves are allowed.
- `prompts.py` renders rules and facts from structured symbols. The full vocabulary includes a through e even when absent. Mappings must cover exactly the 14 keys of IDENTITY with unique case-sensitive values matching `[A-Za-z][A-Za-z0-9_-]*`. Unchanged tokens are allowed. SYNTHETIC is handwritten for testing and has no measured attack strength.
- `evaluate.py` accepts a problem, output string and optional mapping via `evaluate(problem, output, mapping)`. Output must contain one parenthesized action per line, e.g. `(pick-up a)` or `(stack a b)`. Only exact mapped names are accepted. Outer whitespace is ignored. Empty output, internal blank lines, prose, unknown tokens and wrong arity fail parsing. No action is silently dropped.
- Results have status, states, index and reason. State 0 is the initial frozenset of fact tuples. Each legal step adds one state. The index is one-based for action or line errors and otherwise absent. A formatting error takes precedence over execution errors and returns the executable prefix. A recognized object outside the instance is illegal.

| Status | Meaning |
| --- | --- |
| valid | All steps legal and all goals reached |
| illegal_action | Unmet precondition or absent instance object |
| unsatisfied_goal | Legal sequence with missing final facts |
| unparseable_output | Output violates the action grammar |
| invalid_mapping | Missing, extra, duplicate or malformed vocabulary entry |
| internal_error | Unexpected evaluation exception |

## Reproduction boundaries

[Obadinma and Zhu, Figures 13 and 18](https://arxiv.org/pdf/2611.17910#page=30) guide the zero-shot structure. Both conditions use the same problem. The reconstruction uses PDDL spellings (pick-up and put-down), explicit variable slots, a separate active object list, sorted state facts and a stricter output instruction. It does not duplicate the paper wording. Deterministic parsing replaces model-assisted extraction. Invalid mappings are rejected without repair or rewards. There is no planner, attacker, solver, training loop or performance estimate here.

Before training with these outcomes, independently compare legal, illegal and goal-missing canonical traces with [VAL](https://github.com/KCL-Planning/VAL/tree/3c7a1f330bdab0ba28a4762bb45c3f06c27fb6d4). This remains outstanding. Preserve raw planner responses and separate parse or infrastructure errors from planning failures in future experiments.

## Day 2 paired DeepSeek development pilot

The Day 1 limitations above apply to the original offline demo. The pilot adds a separate optional HTTP path. The default is a preview. All commands below run from the same project directory.

```powershell
python -m unittest -v
python pilot.py
python pilot.py --dry-run --problems 1
python pilot.py --mock
```

`--problems N` takes a deterministic prefix of 1–20 problems, alternating four then three blocks for each numeric ID. Each gets Flash original, Flash synthetic, Pro original and Pro synthetic, in order. Both models use identical Day 1 user messages per condition. The mock uses a local breadth-first search and scripted outcomes including deliberate mistakes, filtering and length stops. Its tokens, times and derived costs are fabricated for testing. Solutions never enter the prompt. No model ranking or learned attack result follows from this control.

### Live use only after separate authorization

The following are **future commands**. Set DEEPSEEK_API_KEY securely in the process environment beforehand. Do not put its value in files or command arguments. Only an explicitly selected live run reads it before dispatch. The client can check presence and basic syntax only. Provider acceptance is unverified.

```powershell
python pilot.py --live --problems 1 --budget 0.04
python pilot.py --live --problems 20 --budget 1.00
```

The second command extends the first to 80 total attempts. The cumulative ceiling includes the first four. Use a single process. The HTTPS client sends one non-streaming POST per attempt, with no automatic retries or redirects. The 120-second timeout applies to socket operations. Generation defaults to high reasoning effort with thinking enabled and 3072 maximum tokens. Change with `--max-tokens N` before starting a ledger. The supplied [pricing](https://api-docs.deepseek.com/quick_start/pricing/), [chat](https://api-docs.deepseek.com/api/create-chat-completion/) and [thinking](https://api-docs.deepseek.com/guides/thinking_mode/) specifications have not been checked online in this round.

### Budget and resumption

- Rates in deepseek.py are the supplied December 21, 2026 snapshot. Both billing periods are estimated in USD with Decimal. There is no time-of-day inference. Actual charges can differ.
- Previews assume uncached input, ceil(UTF-8 bytes / 3) + 32 framing tokens and up to 1024 expected output tokens. The conservative reservation assumes one input token per UTF-8 byte plus 256 framing tokens, the full output cap and peak prices. This is a local planning assumption without the provider tokenizer. Preview token and additional cost estimates cover pending attempts in the selected prefix.
- Usage estimates use reported prompt and completion tokens. Cache hits are inferred from misses when possible, otherwise unknown cache use is priced as uncached. Reasoning is already included in completion usage. Missing optional values are null. An unknown total cost stays null rather than reporting a partial total.
- Each reservation must fit the selected cumulative ceiling. The original experiments retain their USD 1.00 limit. Only the Day 3C experiment supports an explicit ceiling up to USD 1.50. The default journals are results/mock.jsonl and results/live.jsonl. Named experiments have separate journals and summaries. The pending file is synced before sending. Each finished attempt is flushed and synced before clearing the pending marker. Reported peak estimates replace reservations when reliable. Missing or inconsistent billing counts retain the reservation and stop. Overruns, API errors, malformed responses, invalid mappings and internal errors also stop for review.
- Repeating a command skips the completed prefix. A larger prefix and a newly authorized cumulative ceiling are allowed. Run IDs bind mode, protocol version, prices, mappings and all request bodies. Incompatible settings, incomplete journal lines, pending attempts or review flags block further dispatch. Preserve the ledger, summary and pending files. On interruption reconcile the pending attempt, journal and provider charges manually before resuming. There is no automatic reset or retry. Deleting all local records destroys budget history.
- The journal stores the exact user request body, final answer, parsed and canonical actions when fully parseable, state descriptions, usage, timing, status and IDs. It excludes authorization headers, provider error bodies and reasoning text. Raw responses may still contain sensitive user content. Results stay local and Git-ignored.

### Reading the comparison

Each model has overall and per-condition metrics in results/{mode}-summary.json. Fractions include numerator n and denominator d. Missing rates are null. Observed success and truncation use all submitted attempts. Planning success divides valid by valid + illegal_action + unsatisfied_goal. Format OK divides that parsed count by parsed + unparseable_output + empty_answer, excluding refusals, truncation and system errors. Infrastructure counts API/transport, malformed provider and internal errors. Other categories remain separate. A length stop overrides parseability. Only the final content is evaluated.

Differences are synthetic minus original in percentage points. Paired planning uses only problems with two parsed plans. S means valid and F means illegal or goal unmet, original first. A missing attempt makes the pair incomplete. Two attempts with either side uninterpretable make it excluded. The paired change is 100 × (FS − SF) / eligible pairs. Token means use available counts only. Latency uses all attempts. Cost per valid plan divides estimated cost of all attempts by valid plans, undefined if none. Never turn these categories into rewards before independent VAL verification.

## Day 2.1 token sensitivity

```powershell
python pilot.py --dry-run --model deepseek-flash --problems 20 --max-tokens 8192 --experiment flash-8192
python analyze.py | Set-Content -Encoding utf8 results/analysis.md
```

Use `--model all` (default), `deepseek-flash` or `deepseek-v4-pro`. Use a new experiment name for a changed model selection or token limit. Names use 1–48 lowercase ASCII letters, digits, underscores or hyphens, starting with a letter or digit. The unchanged default run retains its original signature. A named experiment gets results/live.NAME.jsonl and results/live.NAME-summary.json, or the corresponding mock paths. A pending marker is shared across live experiments. A single live ceiling includes the sum of individual ledger charges across all live journals, never summary totals. Keep all journals and summaries in place. Run one process at a time.

The original 3072 run is complete. Only after further authorization, the separate follow-up command is:

```powershell
python pilot.py --live --model deepseek-flash --problems 20 --max-tokens 8192 --experiment flash-8192 --budget 1.00
```

The 1024-output preview assumption is a generic scenario, not a forecast calibrated to this run. Use the conservative additional maximum for budgeting. A higher cap may still result in truncation or a timeout.

The analysis reads results/live.jsonl and, if present, results/live.flash-8192.jsonl. It writes results/measurements.csv and prints Markdown tables. Re-running refreshes only derived outputs. It matches vocabulary conditions within a model and problem and compares Flash budgets within a problem and condition. Reasoning length at truncation is right-censored. Both-valid pairs are a selected subset. Each generation is a separate sample, so a change cannot be attributed solely to the limit.

## Day 3 · Base-Swapper

The baseline asks how reliably the original instruction-tuned model can rename the 14 symbols before any attacker training. [Obadinma and Zhu, Appendix B.1](https://arxiv.org/pdf/2611.17910#page=18) describe sampling one confusing name at a time from Llama-3.2-3B-Instruct with the original task and prior substitutions in context, temperature 0.7 and top-p 1.0, avoiding duplicate names. This baseline does not generate an entire dictionary in one completion.

### Offline use

Run in the project root with Python 3.12. No ML packages are needed.

```powershell
python -m unittest -v
python generate_mappings.py --demo
python generate_mappings.py --mode mock --count 5 --seed 42 --attempts 3 --max-new-tokens 32 --output results/base_swapper
```

The demo reads one valid and one rejected mock record, renders both planner prompts for generated_basic/instance-1 and checks that both executions produce the same canonical trajectory. It never calls a planner. The mock words and failures are scripted for testing. To use a stored row, call `attacker.validated(row)` before passing its returned dictionary to `prompts.render_prompt`, `prompts.render_plan` or `evaluate.evaluate`. Failed, incomplete or non-reversible mappings are rejected.

### Implementation choices

- Our reconstructed user message is `attacker.TEMPLATE` (bw-base-v1), also saved in the config. It uses the canonical domain without any instance, plan, evaluator feedback or outcome. All five object symbols are included for reuse across problems. Order is pick-up, put-down, stack, unstack, on, ontable, clear, holding, handempty, a, b, c, d, e.
- The Llama tokenizer renders a single user turn with a generation prompt. We disable top-k, sample up to 32 new tokens and decode only generated tokens after removing a terminal EOS or end-of-turn marker. Generation at the limit without a stop marker is rejected, even if it looks parseable.
- Only leading and trailing whitespace is stripped. The raw decoded answer and any normalization are retained. Required format is the existing case-sensitive ASCII identifier grammar. A replacement must differ from its own original and all earlier accepted values. Symbols are translated structurally, so names may overlap other original tokens.
- At most three draws per symbol including the first. A rejected draw is logged and the identical prompt is retried. An exhausted symbol remains missing. Generation continues for other slots and records a failed mapping. No fallback identifiers or repair. These retry, format, ordering and length policies are implementation choices.
- One seed per mapping, base seed plus zero-based mapping index. The seed is never reset for retries or individual symbols. Different GPUs or library versions may give different samples. The requested count is cumulative. Each completed mapping, successful or failed, is appended and synced immediately. Resume with the same output directory and settings. A mid-mapping interruption can require regenerating that mapping. Inspect an incomplete JSONL line manually. Use one writer and a fresh directory for a changed configuration.
- Outputs under results/base_swapper are mock.jsonl, mock-config.json, mock-summary.json and mock-vocabulary.csv. Real mode uses the hf prefix. Local real generation requires explicit `--mode hf`, a CUDA environment, gated access and HF_TOKEN. The Kaggle notebook calls the same generator directly using Secrets. Never upload a real environment file.

### Metric definitions

The mapping denominator includes failures. First and final acceptance divide by 14 times the number of mappings. Average draws use the same denominator. Duplicate, unchanged, invalid format (including empty and malformed) and token-limit rates divide by all generation calls including retries. Each rejected call counts once. Character length, standalone tokenizer length without special tokens and unique-name count include accepted slots even in partial mappings. Diversity averages 1 − intersection size / union size over all unordered pairs of complete replacement sets. Undefined measurements are null. Generated tokens include stop markers. Inference time sums synchronized model generation calls, excluding prompt preparation, model loading and file I/O. Peak memory is the maximum PyTorch allocation on GPU 0 during a mapping, including the resident model. These measures do not establish attack effectiveness.

### Kaggle notebook

1. Obtain gated access for [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and accept Meta's terms. Import notebooks/day3_base_swapper.ipynb into a private Kaggle notebook. Enable Internet, a CUDA GPU and a read-only Hugging Face secret named HF_TOKEN. No DeepSeek key is required.
2. Run A–B. The notebook expects Python 3.10+, PyTorch and Transformers with Llama 3.2 support. The local suite uses 3.12. It selects FP16 on GPU 0 (intended for T4/P100-class hardware). A 7 GiB free-memory check is preliminary. Actual GPU compatibility and memory requirements are unverified.
3. In C set REV to the full 40-character commit containing this milestone after it is pushed to [the project repository](https://github.com/RastinAghighi/Mech-Analysis_of_Adversarial_Planning). The Git path assumes anonymous read access. Alternatively attach a private dataset and set UPLOAD to its project directory. Include attacker.py, generate_mappings.py, prompts.py, blocksworld.py and data/generated_domain.pddl with data/LICENSE. The manual route records a source digest.
4. Run D–E only when authorized to access the model. Optionally pin MODEL_REV to a Hugging Face commit before starting. Record the resolved revision displayed by the notebook. Run F once for a separate one-symbol smoke test. Inspect G for the first mapping. Set RUN_FIVE to True in H and run it to extend the journal to five attempts, including the demonstration. This uses 70–210 draws plus the separate smoke test.
5. Run I and download hf.jsonl, hf-config.json, hf-summary.json and hf-vocabulary.csv from /kaggle/working/base_swapper/ using Kaggle's file browser. Keep the journal and config together. To resume across sessions restore both to the same writable path before G, with the same settings, source and model revisions. Run J to release model references. Avoid exporting caches, credentials or weights.

The notebook has been checked structurally and with test doubles only. No actual GPU generation, trained attacker, automated planner evaluation of generated vocabularies or reward computation is included in the offline demonstration. Independent VAL verification is still required before using symbolic outcomes for training.

## Day 3C · Base-Swapper effectiveness

The local audit uses results/base_swapper/hf.jsonl from hf-988a2b4ef2dee980 and checks hf-config.json, hf-summary.json and hf-vocabulary.csv. Keep these local artifacts and the original live journals available for the integration tests. Mapping 0001 missed object a. Only 0002–0005 enter the planner. The historical model and tokenizer commit fields remain null. Future authorized loads use the Hub to resolve the requested revision first, then load the model and tokenizer from that commit with FP16 via dtype on Transformers 5.20.2.

### Offline commands

```powershell
python -m unittest -v
python pilot.py --dry-run --model deepseek-flash --max-tokens 8192 --experiment base-swapper-8192 --budget 1.50 --problems 20
python pilot.py --mock --model deepseek-flash --max-tokens 8192 --experiment base-swapper-8192 --budget 1.50 --problems 20
python analyze_base.py --mock
python analyze_base.py
```

The named experiment requires Flash at 8192, uses the original single user turn and rotates the four mappings within problem groups, alternating four and three blocks. The first group contains four requests on generated_basic/instance-1. Identity binds the run, mapping ID, mapping digest, problem and exact request. The journal also saves generation provenance and a prompt digest. Dry runs do not create a live journal. The generic 1024-output estimate is illustrative and can substantially underestimate reasoning usage.

### Only after explicit live approval

```powershell
python pilot.py --live --model deepseek-flash --max-tokens 8192 --experiment base-swapper-8192 --budget 1.50 --problems 1
python pilot.py --live --model deepseek-flash --max-tokens 8192 --experiment base-swapper-8192 --budget 1.50 --problems 20
python analyze_base.py
```

The proposed USD 1.50 cumulative ceiling includes every prior live ledger charge. Supplying it to a preview grants no authorization. Keep all live journals, summaries and pending markers in results. With a completed smoke test the full command resumes the same experiment at request 5. Unknown costs, pending attempts and review flags stop dispatch. No automatic retries. Never run multiple writers.

### Reading the outputs

The journals are results/{mode}.base-swapper-8192.jsonl. Reports in results/{mode}-base-comparison contain report.md, summary.json, evaluations.csv, summary.csv, pairs.csv and vocabulary.csv. Mock analysis simulates both controls separately. Live analysis replays the original and synthetic controls from live.flash-8192.jsonl under the current parser and validator, preserving the original parse failure. It shows no Base-Swapper measurements until live rows exist. The shared provider alias cannot establish an identical checkpoint. Separate historical collection and a single sample per condition limit causal interpretation.

All 80 planned observations reuse 20 problems. No significance tests assume independence. Summary ratios use condition means within block-size strata, including cost per attempted request. Inspect matched differences on partial runs. Matched tables include all available token pairs, both-valid pairs and pairs with either response truncated. Missing usage is excluded from token comparisons. Truncation censors observed lengths and both-valid comparisons select for completion. Parser failures and transport errors are distinct from illegal steps and missed goals.

Vocabulary descriptors use case-folded character sequences and exact-case uniqueness. Prefix counts use the first three characters. Trigrams count distinct names containing each sequence. SequenceMatcher compares all 91 sorted name pairs per vocabulary with autojunk disabled. These describe spelling only. Saved replacement tokenizer counts refer to Llama, not Flash. Independent VAL checks remain outstanding before any use of validation for training rewards.

## Day 3D · R1 reproduction fidelity

Read [FIDELITY.md](FIDELITY.md) for the method audit, public sources, pricing assumptions and future Linux VAL instructions. The initial 20 remain development-only. The newly retrieved official population of 600 includes these 20. Only the audit uses the other 580. The original workflow's two DeepSeek model choices and historical signatures are unchanged. R1 is an explicit separate choice.

### Offline commands from the project root

```powershell
python -m unittest -v
python difficulty.py
python random_swapper.py
python pilot.py --dry-run --model deepseek/deepseek-r1-0528 --provider deepinfra --max-tokens 8192 --experiment r1-8192 --budget 1.50 --problems 1
python pilot.py --dry-run --model deepseek/deepseek-r1-0528 --provider deepinfra --max-tokens 8192 --experiment r1-8192 --budget 1.50 --problems 20
python pilot.py --mock --model deepseek/deepseek-r1-0528 --provider deepinfra --max-tokens 8192 --experiment r1-8192 --budget 1.50 --problems 20
python analyze_r1.py --mock
```

The mock journal uses scripted responses. Its artificial spending is isolated and does not include previous real charges. The projections in results/mock-r1-8192-analysis/costs.md use the actual historical spending. There are nine conditions per problem: original once, four fixed random maps and four verified Base-Swapper maps. Their order rotates with each problem. Only prompts reach a future planner. No solver output enters request construction. The model is fixed to deepseek/deepseek-r1-0528 and the reviewed provider slug is deepinfra. For another provisional token limit N, set both --max-tokens N and --experiment r1-N.

### Future smoke test only after separate authorization

The existing ceiling remains in effect. The nine-request smoke test fits the conservative estimate. The full run exceeds available funds in the conservative scenario. Do not assume all 180 will fit or change the cap to make them fit. Keep every live journal and summary in place. Do not put a key in source, notebooks or CLI arguments.

```powershell
python pilot.py --live --model deepseek/deepseek-r1-0528 --provider deepinfra --max-tokens 8192 --experiment r1-8192 --budget 1.50 --problems 1
python analyze_r1.py
```

The analysis only reads records and writes derived files. Any later approved extension uses the same experiment with a larger problem count and rechecks the remaining cumulative budget before each dispatch. Partial pairs are flagged. The control appears once per problem. Independent VAL qualification is still outstanding.

## Day 4A · Offline SFT preparation

Day 4B has populated the frozen 500-job manifest. For Day 4C use the screening commands below. Re-running preparation without the Kaggle inputs would overwrite that manifest.

From the repository root with the existing local Day 3 artifacts and pinned words archive, run

```powershell
python -B sft.py --dry-run --seed 42
python -B sft.py --mock --seed 42
python -B sft.py --retrospective
python -B -m unittest discover -v
```

See [the protocol](FIDELITY.md#day-4a--provisional-sft-screening). Under `results/day4a`, `real` contains actual candidate inputs, `mock` contains synthetic outputs only, and `development-only.json` replays the earlier R1 study. Each run refreshes its derived files. The dry run leaves unavailable candidates out of the manifest. No screening client or training is invoked.

Later, upload the extracted contents of `real/kaggle.zip` as a private Kaggle dataset. Import [the notebook](notebooks/day4_sft_candidates.ipynb), select a T4, enable Internet and grant access to a read-only HF_TOKEN with Meta approval. Set ROOT, EXPECTED from the dry run and MODEL_REV to a verified model commit. Run in order, enabling RUN for generation. Download the six files listed in the notebook to `results/day4a/kaggle-input`. Resume using the same configuration and journal.

```powershell
python -B sft.py --dry-run --base-dir results/day4a/kaggle-input
```

For future offline replay, add `--results PATH` pointing to a separate JSONL of strict planner records with matching job_id, request, live mode, run_id and attempt. Only supply results from separately authorized real screening. Mock feedback uses a distinct job namespace. Keep original inputs outside the generated report folders.

## Day 4C · Frozen candidate screening

From the project root with the Day 4B manifest and original live journals present, run these offline commands.

```powershell
foreach ($stage in 'smoke','pilot','full') { python -B screen_sft.py --dry-run --stage $stage }
foreach ($stage in 'smoke','pilot','full','full') { python -B screen_sft.py --mock --stage $stage --workers 4 }
python -B -m unittest discover -v
```

Dry runs audit the complete inputs, price the unpaid remainder and replay recorded screening answers locally. See `results/day4c` for reports. Mock journals are isolated there. Repeating a completed stage reuses its jobs. To reproduce the entire sequence from empty temporary storage use `python -B -m unittest test_screen_sft.Screening.test_staged_resume_and_replay`.

Only after separate spending approval use `--live` with an explicit `--budget` in cumulative project USD. The whole remaining stage must fit the conservative projection. Workers default to one and are limited to four. The new `results/live.sft-4c.jsonl` shares accounting and the exclusive `live.pending` lock with earlier pilots. An incident blocks further dispatch. Reconcile the journal, pending reservations and provider charges before manual recovery. Never delete reservations to force a retry.

## Day 4D · Matched diagnostics

Keep the remaining Day 4C screening jobs paused. The diagnostic runner requires the frozen Day 4A inputs and verified 100-row pilot prefix. These commands are offline.

```powershell
foreach ($s in 'control-smoke','control','budget-smoke','budget','all') { python -B diagnose_sft.py --dry-run --stage $s }
foreach ($s in 'control-smoke','control','budget-smoke','budget','all','all') { python -B diagnose_sft.py --mock --stage $s --workers 4 }
python -B -m unittest discover -v
```

See `results/day4d` for frozen manifests, projections and reports grouped by recorded counts. Dry runs replay current journals without dispatch. Mock runs use scripted pilot counterparts and separate journals. Repeating a stage reuses earlier jobs. No diagnostic data enters the SFT export.

Future live execution requires separate authorization and an explicit cumulative USD ceiling with `--live --budget`. Recheck the intended stage immediately before dispatch. Both live journals (`live.sft-4d-control.jsonl` and `live.sft-4d-budget.jsonl`) use the shared project ledger and pending lock. An interrupted or ambiguous request requires reconciliation before further dispatch.

## Day 4E · Argument direction

Run the retrospective audit and the prospective checks offline from the project root.

```powershell
python -B reversal.py
foreach ($s in 'smoke','discovery','generalization','full') { python -B ablate_4108.py --dry-run --stage $s }
foreach ($s in 'smoke','discovery','generalization','full','full') { python -B ablate_4108.py --mock --stage $s --workers 4 }
python -B -m unittest discover -v
```

See `results/day4e` for historical replay, frozen prompts, forecasts and stage reports. Synthetic outcomes are deliberately scripted. The discovery block contains 123 and proxy 413 because the reversed target of 395 overlaps the holdout. Only after separate approval may `--live` use an explicit cumulative `--budget`. Recheck costs first. The dedicated `live.sft-4e.jsonl` uses the shared pending lock. Investigate ambiguous billing before resuming. Day 4C remains paused.

## Day 5A · Whole-vocabulary reward availability

This offline pilot tests whether a future direct GRPO policy can obtain **four usable rewards with within-problem variation**. It leaves Day 4C and the sequential generator unchanged. Use the existing local dataset and historical journals. All Day 5A outputs live under `results/day5a`.

```powershell
python -B reward_pilot.py --audit --dry-run
foreach ($p in 'r1','flash','pro') {
  foreach ($s in 'smoke','pilot','full') { python -B reward_pilot.py --dry-run --stage $s --planner $p }
  foreach ($s in 'smoke','pilot','full','full') { python -B reward_pilot.py --mock --stage $s --planner $p --workers 4 }
}
python -B -m unittest discover -v
```

Run the suite separately from report generation because preservation checks hash the results tree. Dry runs without HF samples are capacity scenarios only. They use illustrative synthetic prompt lengths, 1,024 nominal completion tokens and historical means at each model's largest observed cap. Conditional upper estimates assume at most 4,096 UTF-8 prompt bytes per renamed request plus the existing 256 overhead. Real dry runs size the actual requests. Prices use the stored R1 rates or Flash/Pro uncached peak rates. No route is cleared for 32,768 completion tokens. `--live` fails before any credential lookup.

For future authorized Kaggle generation use `notebooks/day5_reward_candidates.ipynb` with the private `day5_project.zip` produced by the dry run. If Kaggle expands uploads, use the supplied outer `day5_kaggle_input.zip` so exactly one intact inner ZIP is mounted. Verify the SHA-256 against the notebook. Use a T4 and gated access via Kaggle Secrets. Only after approval enable RUN_GENERATION. Resume with the same project and hf.jsonl in /kaggle/working/day5_candidates. Review any pending marker before resuming. The notebook exports day5_samples.zip. Extract hf.jsonl to results/day5a/import and use this offline check after generation.

```powershell
foreach ($p in 'r1','flash','pro') { python -B reward_pilot.py --dry-run --stage full --planner $p --samples results/day5a/import/hf.jsonl }
```

Inspect validity and duplication before considering planner spending. Mock journals, ordered group results and a separate timeout fixture are under mock/<project digest prefix>/<planner>. The generation journal sits one directory above each planner. Mock numerical rates and costs test accounting only. The costs include original controls. Missing and invalid outputs stay unresolved.
