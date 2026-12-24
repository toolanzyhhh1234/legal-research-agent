# Track B · Australian legislation and decisions

[Project overview](../../README.md) · [Run evaluations](../evaluations.md)

*Experiment notes from December 2026. Prices, model behaviour and corpus sizes refer to those runs.*

**Subset `oalc-s1`** (15,439 documents, 1.07 billion characters, about 10% of OALC):
- Every in-force Act of the Commonwealth, NSW, Queensland, WA, SA and Tasmania (no bills).
- High Court, NSW Court of Appeal, NSW Court of Criminal Appeal and Full Federal Court decisions from 2020 to 2025.
- The source documents of the Open Australian Legal QA (OALQA) questions.

How the subset is prepared:
- **Catalog.** One 41-second pass over the 9.4 GB `corpus.jsonl` records every document's metadata and byte offset (`indexes/oalc_catalog.sqlite`). Any document can then be read with one seek, and subsets are SQL queries.
- **Paragraph numbers.** These are recovered per source. Federal Court decisions print them. In NSW Caselaw and High Court `.docx` decisions the printed numbering restarts after every block quote (an HTML-list extraction artefact), so paragraphs are counted instead. High Court decisions extracted from RTF or PDF have lost their numbers and are left unparagraphed.
- **Files.** Documents are exported as Markdown: `<jurisdiction>/legislation/{acts,instruments}/<title>.md` and `<jurisdiction>/decisions/<COURT>/<year>/<year>-<court>-<n>.md`. Each file has a metadata header, decision paragraphs are marked `[n]`, and `INDEX.tsv` lists all files (1.1 GB in all).
- **Search index.** An FTS5 BM25 index covers 760k paragraph-aware chunks of about 1,500 characters (2.0 GB). `search --in <folder>` restricts results to a folder. In the sandbox, `rg` over the whole subset takes about 0.5 s.

**Dev set.** OALQA has 2,124 GPT-4-generated questions, each from one chunk of an older OALC version.
- 114 are dropped because their source document is not in the subset.
- 51 are dropped as stale: fewer than half of the source chunk's 8-word shingles are still in the current text (matching ignores case, whitespace and quote style).
- 1,959 are kept. Each has gold chunks in our index.
- Runs use a fixed sample of 100: 50 on decisions and 50 on legislation, with at most 3 airworthiness directives (see below).
- Caveat: the questions name their document and reuse its wording, so they favour BM25. Use them for tuning, not headline results.

| Config | DeepSeek / Muse | Decisions / legislation (DeepSeek) | Gold doc in top 10 |
|---|---:|---|---:|
| B0 closed book | 0.22 / 0.18 | 0.17 / 0.27 | – |
| B1 BM25, top 10 chunks | 0.94 / 0.92 | 0.95 / 0.93 | 0.99 |
| A3 bash + `search` (sandbox) | 0.95 / 0.95 | 0.95 / 0.95 | gold file seen 100%, read 98% |

Paired, A3 minus B1: +0.010 by DeepSeek (95% CI −0.030 to +0.050) and +0.035 by Muse (+0.005 to +0.075). When the question names its document and reuses its wording, BM25 RAG nearly matches the agent. B1 minus B0 is +0.72 (+0.64 to +0.80). A3 needs about 5 commands per question, and B1 about 5k tokens.

**Content filtering by Muse's API.** Some legitimate legal questions get `stop_reason=content_filter` ("The response was filtered due to the prompt triggering our content management policy"). In the first sample, 20 of 100 questions were filtered: 16 Commonwealth airworthiness directives (`AD/...` instruments under the Civil Aviation Safety Regulations), a CASA flight-training instrument, a NSW pesticides regulation and one NSW Supreme Court decision. Directives make up 128 of the 318 legislation questions in OALQA. The changes:

- **The filter seems to judge only the latest user message.** Repeating a refused prompt was refused 10 times out of 10. A follow-up turn after the refusal ("Please answer the question above.") was answered 10 times out of 10.
- **Agents.** They recover on their own: a refused turn has no tool call, so the react loop sends its "continue" message.
- **B0 and B1** now do the same once (`generate_retry_filtered`), and record `content_filter` = none / recovered / filtered in sample metadata. `compare_runs.py` reports `filt_hit` (the filter stopped any response) and `filtered` (it stopped the final answer). `--pair … --answered-only` compares only questions neither run had filtered.
- **The dev sample** has at most 3 directives (`MAX_AIRWORTHINESS` in `legal_agent.data.oalqa`). The decision half is unchanged.

On the new sample, the filter fired on 5 questions in every config, and every run recovered.

In the first sample, B0 and B1 scored 0 on all 20 filtered questions, and A3's +0.22 over B1 was mostly robustness to the filter. On the other 80 questions it was +0.056 (+0.013 to +0.106). The filter is a product risk: it refuses legitimate questions about aviation safety law.


## Deterministic tasks (citation matcher)

`legal_agent.data.citations` extracts every decision's case citations (medium-neutral and report citations) and legislation citations (section plus named Act, in the "Legislation Cited" header and in paragraphs, including short titles the decision defines, such as "FW Act") and resolves them to subset documents and section headings (`indexes/oalc-s1-citations.sqlite`). About 98% of medium-neutral citations to courts the subset holds in full resolve. Of header citations naming an Act and a section, about 90% resolve to the Act and 94% of those to the section.

From it, `legal_agent.data.oalc_tasks` generates 300 questions with exact answers (`data/oalc/tasks-oalc-s1.jsonl`, reproducible from the subset):

- **resolve** (100): "Which decision in the corpus is reported at 152 ACSR 80? Give its medium-neutral citation." The gold answer is the decision the report citation is printed beside, as a parallel citation, at least twice in the subset, and always with the same MNC.
- **section** (100): "Which section of the Civil Liability Act 2002 (NSW) is headed 'General principles'?" These come from principal Acts only (no amending Acts), drawn in turn from each jurisdiction.
- **citing** (100): "Which decisions of the NSW Court of Appeal given in 2022 cite section 5B of the Civil Liability Act 2002 (NSW)? List every one." The gold answer has 2–5 decisions. An item is kept only if a deliberately loose reading of "cite" gives the same set (`may_cite`, below).

Answers end with an `ANSWER:` line, scored by exact match (all gold, nothing else) plus precision, recall and F1. No judge is involved.

| Config | Exact (all 300) | resolve | section | citing (exact / F1) |
|---|---:|---:|---:|---|
| B0 closed book | 0.01 | 0.01 | 0.03 | 0.00 / 0.01 |
| B1 BM25, top 10 chunks | 0.57 | 0.24 | 0.97 | 0.51 / 0.76 |
| A3 bash + `search` (sandbox) | **1.00** | 1.00 | 1.00 | 1.00 / 1.00 |

A3 minus B1: +0.43 exact (95% paired CI +0.37 to +0.48). A3 needs about 3 commands for resolve and section questions, and 14 for citing questions (~80k tokens). B1 fails resolve questions because a report citation such as "152 ACSR 80" rarely appears in the reported decision itself, only in later decisions that cite it.

**The agent audited the gold.** In the first version, A3 scored 0.97 exact. Every miss was a gold error:

- **9 citing items.** A3 listed every gold decision plus real citing decisions that the matcher and the loose filter had both missed: "s.28A(2)", "(s188 Crimes Act 1900)" in a sentencing table, "the Criminal Code (Cth)" for the Criminal Code Act 1995, a section at the end of a 20-item list, a sentence-final "ss 15AA and 15AB.", a headnote-only mention, and a decision with 2022 orders but a 2023 citation.
- **1 resolve item.** "20 NSWLR 114" (R v Moffitt, 1990) had been paired with [2004] NSWCCA 131, because any report and MNC on the same line were paired, even when they belonged to different cases.

Fixes:
- A report and an MNC are now paired only when they are separated by nothing but punctuation.
- `may_cite` now searches the whole text, accepts those forms, and matches the year by decision date or by citation.

The regenerated set (84 resolve and 30 citing items changed; the first version's logs are kept outside the repo) is the one reported above. On it the agent makes no errors.

**What these tasks are worth.** They test the harness, not legal judgement. Citation lookup and "which cases cite s X" are useful research steps, but a citator does them deterministically. That the agent saturates them shows that the sandbox, corpus layout and `search` command are enough to find and verify citations across a billion characters of legislation and case law. Further gains need harder tasks with economic value, such as checking whether a brief's citations support its propositions. That is Track C.
