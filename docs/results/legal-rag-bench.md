# Track A · Victorian criminal law

[Project overview](../../README.md) · [Run evaluations](../evaluations.md)

*Experiment notes from December 2026. Prices, model behaviour and corpus sizes refer to those runs.*

Track A, Legal RAG Bench, 100 questions, `muse-ember-1.1` via the Responses API. Each answer is graded by two judges (C = 1, P = 0.5, I = 0; ± is a 95% CI):

| Config | Muse self-grade | DeepSeek V4.1 Flash (second opinion) | Gold passage retrieved (top 1 / 5 / 10 / 20) | MRR |
|---|---:|---:|---|---:|
| B0 closed book | 0.68 ± 0.09 | 0.62 ± 0.09 | – | – |
| B1 BM25, top 10 in prompt | 0.83 ± 0.07 | 0.82 ± 0.07 | 0.16 / 0.36 / 0.47 / 0.56 | 0.26 |
| A2 agent, `search` + `read` (MCP) | 0.90 ± 0.06 | 0.89 ± 0.06 | gold passage read in 95% of questions | – |
| A2-F: A2 + forced final answer when the budget runs out | 0.94 ± 0.04 | 0.95 ± 0.04 | as A2 | – |
| A1 agent, `bash` in a sandbox (+ forced final answer) | 0.965 ± 0.03 | 0.965 ± 0.03 | gold passage read in 97% of questions | – |
| A3 agent, A1 + a BM25 `search` command in the sandbox | 0.965 ± 0.03 | 0.965 ± 0.03 | gold passage read in 96% of questions | – |

B1 breakdown (DeepSeek grades): when the gold passage was among the 10 in the prompt (47 questions) the score is 0.96; when it was not (53 questions) it is 0.69, against 0.55 closed-book on the same questions. Retrieval is the bottleneck: the benchmark's questions are deliberately worded differently from their passages.

A2 (ReAct agent, budget of 50 messages ≈ 24 tool calls): +0.075 over B1 on DeepSeek grades (95% paired bootstrap CI +0.005 to +0.145; better on 20 questions, worse on 7). The agent read the gold passage in 95 of 100 questions, against 47 with it in B1's top 10, so retrieval is largely solved. Of the 9 answers DeepSeek graded incorrect, **7 ran out of budget before submitting**, mostly after reading the gold passage; the other 2 read the gold passage and still concluded wrongly. Per question: ~20 tool calls (~10 searches, ~10 reads), ~89k tokens (35% served from the provider's prompt cache), about $0.006 at Muse's post-promotion prices (with self-grading).

A2-F (stopping policy): if the agent exhausts its 50-message budget without calling `submit()`, one more model call with no tools asks for its best final answer from the research so far. Model calls are cached, so A2-F replays A2's trajectories exactly and only the 8 budget-exhausted questions changed: 6 went from incorrect to correct (or correct/partial), 1 stayed correct and 2 stayed incorrect. +0.060 over A2 on DeepSeek grades (95% paired CI +0.020 to +0.110) and +0.135 over B1 (+0.065 to +0.205). The cost is at most one extra model call per question. The remaining errors (questions 1, 25, 31, 62 incorrect; 53 and 92 partial) all read the gold passage, so they are interpretation errors rather than retrieval errors.

A1 (Bash agent): the same model, system prompt, 50-message budget and forced final answer as A2-F, but the only research tool is `bash` in a Docker sandbox holding the passages as Markdown files (`/corpus/<part>/<section>/<id>.md`, plus `TOC.md`), mounted read-only, with no network. Output is capped at 10,000 characters with a note saying how much was cut and how to narrow the command. So A1 vs A2-F compares the tools only.

- **Accuracy:** 0.965 with both judges, +0.015 over A2-F on DeepSeek grades (95% paired CI −0.010 to +0.050). That is not a significant difference: the two agents differ on 3 questions (A1 better on 1 and 62, worse on 44). Both get 25 and 31 wrong.
- **Retrieval:** A1 saw the gold passage's file in every question and printed at least half of it in 97 (A2-F read it in 95). The agent uses `rg -i -l` / `rg -n` to survey, then `cat`s whole section folders, which BM25 snippets cannot do.
- **Cost:** fewer calls (median 14 vs ~20), but large outputs accumulate in the context: ~67k characters of command output and 2.8 truncated commands per question, ~228k tokens per question (49% cached), about **$0.0105 per question, 1.8× A2**. 6 questions needed the forced final answer (A2-F: 8).

On this corpus (4,876 passages, 23 MB) grep over files is at least as good as BM25 search behind a tool, at about twice the token cost. The comparison needs repeating on OALC, which is far too large to grep in full.

A3 (Bash + `search`): A1's sandbox plus a `search [-k N] words...` command running the same BM25 index, query handling and snippets as A2's MCP tool, but printing file paths (`1/1.2/1.2-c2-s2.md  title`) so results can be `cat`ed. The command's code and the index are mounted read-only from the repository (`sandbox/compose-search.yaml`). The prompt is A1's plus one paragraph describing the command.

- **Accuracy:** 0.965 with both judges, the same as A1 (paired difference 0.000, CI −0.020 to +0.020) and +0.015 over A2-F (CI −0.005 to +0.045). A3 and A1 differ on 3 questions only.
- **Tool use:** `search` was used in 99 of 100 questions, about 5 searches per question, while `rg`/`grep` still appear in ~4 commands per question for exact phrases and case names (A1: ~9). Calls fell from 15.2 to 11.5 per question; only 1 question needed the forced final answer (A1: 6, A2-F: 8).
- **Cost:** ~155k tokens per question (42% cached), about **$0.0084 per question**: 20% cheaper than A1, 1.4× A2.

So on Legal RAG Bench the three tool designs reach the same accuracy (differences of 1–3 questions), and they differ mainly in cost and steps: ranked search reduces the number of steps, and the shell lets the agent read whole section folders. Accuracy here has reached the benchmark's ceiling: questions 25 and 31 are wrong for every agent, and both have debatable reference answers. In Q25 the agents call a long-time customer identified from CCTV *recognition* evidence, where the reference says *comparison* evidence. In Q31 they say nuclear DNA links Joseph "provided he and Kyle are not identical twins", where the reference says the information is insufficient for exactly that reason. Telling the tool designs apart needs a harder, larger corpus: Track B.

Compare runs with `scripts/compare_runs.py` (`--pair TASK_A TASK_B` adds a paired bootstrap of the judges' scores). Its token and cost columns count only model calls actually made in that run: a run replayed from the cache (like A2-F) under-reports, so take A2's figures for A2-F's agent cost.

Judges: on B0, Muse and DeepSeek agree exactly on 82% of answers (Cohen's kappa 0.70); Muse grades its own answer higher on 14 questions and DeepSeek higher on 4. Re-grading the same answers, DeepSeek agrees with itself on 89% and Muse on 93%.

Retrieval-only metrics (no model calls) come from `scripts/eval_retrieval.py`. Porter stemming helps slightly (recall@10 0.47 vs 0.40 without); weighting titles ×2 makes no difference.

## Model check

Before the benchmark, the [model check](../../scripts/check_model.py) tested Muse Ember 1.1 on 9 December 2026. Both Chat Completions and the Responses API supported tool calls. Only the Responses API returned encrypted reasoning items that could be replayed between calls. These runs used `-M responses_api=true`. Even a one-sentence answer could consume 400–500 reasoning tokens.
