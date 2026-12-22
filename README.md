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
- The ceiling must fit each next reservation and cannot exceed USD 1.00. The default journals are results/mock.jsonl and results/live.jsonl. Named experiments have separate journals and summaries. The pending file is synced before sending. Each finished attempt is flushed and synced before clearing the pending marker. Reported peak estimates replace reservations when reliable. Missing or inconsistent billing counts retain the reservation and stop. Overruns, API errors, malformed responses, invalid mappings and internal errors also stop for review.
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
