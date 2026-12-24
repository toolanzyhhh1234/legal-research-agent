# Track C · US citation checking

[Project overview](../../README.md) · [Run evaluations](../evaluations.md)

*Experiment notes from December 2026. Prices, model behaviour and corpus sizes refer to those runs.*

## Results at a glance

On the **390 test excerpts in LePhantomCite**, I compared Muse Ember 1.1 answering directly with the same model using research tools. These scores use the benchmark's original labels and span-counting method.

| Approach | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Closed book (B0, `us_cite_closed_book`) | 47.1% | 55.6% | 51.0% |
| Shell and citation lookup (A3, `us_cite_agent` before the audit) | 64.3% | 96.4% | 77.1% |
| Revised instructions and lookup tool (A3 v2, `-T pincite_span=true`) | 69.7% | 89.1% | 78.2% |
| Revised agent, repeat run | 71.5% | 89.4% | 79.5% |
| Revised agent with CourtListener fallback | 70.6% | 93.1% | 80.3% |

The last configuration still flagged **48 of 173 excerpts labelled clean**. An [audit of the original agent](track-c-fp-audit.md) found both model mistakes and possible errors in the source briefs. The audit used one model annotator without legal review. I used the test results to refine the system, so the later runs are exploratory.

Counting each labelled error only once gives the CourtListener configuration an F1 of 78.2%.

## External comparisons

The [LePhantomCite paper, Table 2](https://arxiv.org/pdf/2606.21155v3#page=9) reports six agents on the same 390 test excerpts. The table below gives the authors’ scores. The last column shows how the same model scored without the agent in their experiments. The README highlights the highest F1 for each of the paper’s two harnesses.

| Harness | Model | Precision | Recall | Agent F1 | F1 without agent |
| --- | --- | ---: | ---: | ---: | ---: |
| Claude Code | Opus 4.8 | 76.1% | 62.8% | 68.8% | — |
| BOED | GPT-5 | 40.8% | 84.4% | 55.0% | 45.2% |
| BOED | Qwen3.6-27B | 28.9% | 65.0% | 40.0% | 37.4% |
| BOED | GPT-OSS 120B | 21.1% | 55.1% | 30.5% | 20.0% |
| BOED | Gemini 2.5 Flash | 16.9% | 66.9% | 27.0% | 32.0% |
| BOED | Qwen3-8B | 12.0% | 41.1% | 18.6% | 20.7% |

**Independent report.** [Brian Walters reports 72.5% F1 for Verity with Opus 4.8](https://www.texastowinglawyer.com/blog/same-engine-garage-build-a-solo-lawyers-citation-checker-on-princetons-ai-benchmark) on the 390 excerpts using the benchmark scorer. He ran it once with case lookup, without web search or his usual citation scripts. This result comes from the developer, separately from the paper. I did not rerun the external systems.

**How to read the comparison.** The original Muse agent scored 77.1% F1, 8.3 points above Claude Code. Claude Code was more precise (76.1% vs 64.3%), while the Muse agent had higher recall (96.4% vs 62.8%). That trade-off matters when a reviewer has to investigate every flag.

- **What changed with the same model?** In this project, moving from closed-book Muse to the original agent added 26.1 F1 points. In the paper, moving from GPT-5 alone to BOED added 9.8 points. These changes include the prompts, tools and evidence available to each model.
- **What evidence could each agent see?** The [benchmark authors](https://princeton-polaris-lab.github.io/legal-hallucination-webpage/) gave BOED up to 30 steps and Claude Code up to 30 turns with CourtListener and web access. A Claude Code turn could include multiple calls. The Muse agent had a 30-command budget and a local, page-marked corpus whose volume selection used citations from the benchmark. Its optional CourtListener index adds metadata only.
- **Which score should I compare?** The chart uses the original labels and the paper’s span-counting formula. The [local scorer](../../src/legal_agent/evals/us_cite.py) normalises text and ignores predictions matching only optional spans. Exact scorer parity has not been verified. The 77.1% run preceded the test audit. Later revisions used its findings, and the revised agent scored 78.2% and 79.5% across two runs without CourtListener. The 80.3% run alone cannot establish the benefit of the fallback.

A controlled harness comparison would hold the model, corpus, scorer and budget fixed and use fresh examples.

## How the agent checks a citation

The agent uses a shell inside a Docker sandbox to search a local collection of US opinions. Its [citation tool](../../src/legal_agent/tools/cite_cli.py) resolves reporter references and locates page markers. The agent can then read the opinion in context and flag the specific words it believes are wrong. An optional CourtListener index supplies names and dates for some citations missing from the collection.

```mermaid
flowchart LR
    Q[Brief excerpt] --> A[Inspect AI agent]
    A --> T[Citation lookup]
    T --> C[US opinions and page markers]
    T --> L[Optional CourtListener index]
    A --> S[Sandboxed shell]
    S --> C
    A --> E[Flagged spans]
    E --> G[Compare with labelled errors]
```

## Benchmark and scoring

**Task.** [LePhantomCite](https://huggingface.co/datasets/ai-law-society-lab/Legal_Phantom_Citation) (CC BY 4.0) gives excerpts of real US briefs, some with injected errors: non-existent cases, case-name mismatches, wrong pincites, misquotes and misrepresented holdings. The system lists the erroneous spans. Scoring follows the paper: a predicted span matches a gold span if either contains the other after normalisation; precision and recall are micro-averaged over spans; spans the dataset marks optional are ignored. The test split has 390 excerpts, 173 of them clean. No judge model is needed.

**Corpus.** The [Caselaw Access Project](https://static.case.law) bulk export (CC0) in two parts. The first is every published volume of U.S., S. Ct., L. Ed. 2d, F., F.2d and F.3d (to vol. 934). The second is every other volume (F. Supp., F. Supp. 2d, state reporters, …) that a LePhantomCite excerpt cites. Those volumes are chosen from the citation strings the system also sees, never from the gold labels. But it makes the corpus fitted to the benchmark: a citation to an uncovered volume elsewhere in the same reporter would get "not in the corpus". That is 3,319 volumes and 966,262 opinions, 14 GB of Markdown (`legal_agent.data.cap`). Each opinion keeps its page breaks as `[*512]` markers, so pincites can be checked. About 80% of the test set's citations fall in these reporters; Westlaw/LEXIS-only cites, F.4th and recent F.3d volumes are not covered.

**Tools.** The sandbox (`sandbox/compose-us.yaml`, image `legal-research-agent-sandbox-us:1`) mounts the corpus read-only, with a `cite` command (`legal_agent.tools.cite_cli`):
- `cite "830 F.3d 511, 514"` gives the case at that cite, its file, and where page 514 starts.
- When the citation points inside a case, `cite` says which one, or that it is "not in the corpus".
- `cite --name "Urban Outfitters"` searches case names.

### Recall by error type

The external rows come from [Table A6](https://arxiv.org/pdf/2606.21155v3#page=29) of the benchmark paper. The five recall columns below count each labelled error once in our runs.

| System | Invented case | Wrong name | Wrong page | Misquote | Misrepresented holding |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse, no tools (B0) | 96.8% | 72.1% | 21.8% | 34.8% | 55.7% |
| Muse, original agent (A3) | 100.0% | 98.5% | 72.7% | 93.5% | 88.5% |
| Muse, revised agent (A3 v2) | 96.8% | 73.5% | 76.4% | 87.0% | 87.0% |
| Muse, revised agent with CourtListener | 100.0% | 85.3% | 76.4% | 89.1% | 90.1% |
| BOED with GPT-5 | 100.0% | 100.0% | 52.8% | 95.2% | 83.2% |
| Claude Code with Opus 4.8 | 93.5% | 83.8% | 3.6% | 71.7% | 66.4% |

B0 already finds fabricated cases. It misses most wrong pincites and misquotes, which need the opinion's text and pagination. It also flags something in 69 of the 173 clean excerpts.

Recall follows the paper: matched predictions divided by gold spans, so two predictions inside one gold span count twice. Counting each gold span once, recall is 89.7 for A3 (F1 74.9) and 54.4 for B0. Recall by type counts each gold span once. A prediction that matches a scored gold span counts even if it also matches an optional one (for example, a citation with a wrong pincite whose case name the brief misspelt). Earlier versions of the scorer dropped such predictions, which cost A3 one wrong pincite and v2 one match; the numbers here use the fixed scorer.

- **A3 vs B0.** +0.25 F1 counting gold spans once (95% bootstrap CI +0.20 to +0.29). The gain is in the types that need the opinion: wrong pincites 22% → 73%, misquotes 35% → 94%, misrepresented holdings 56% → 89%.
- **Page coverage.** The original agent had higher recall for wrong page references than BOED with GPT-5, but lower recall for misquotes. Our CAP files preserve printed page breaks. The [paper](https://arxiv.org/pdf/2606.21155v3#page=9) reports that 19.9% of retrieved opinions lacked usable text or pagination.
- **How the agent works.** About 14 commands per excerpt: `rg` and `sed` to read opinions around a `[*page]` marker, and `cite` about 2.3 times. 6% of excerpts needed the forced final answer. About 248k tokens per excerpt (55% cached), $0.012 per excerpt at Muse's post-promotion prices, about $4.50 for the test set. 82 minutes with 8 in parallel.
- **False positives.** The agent still flags something in 68 of the 173 clean excerpts (B0: 69). Of 177 false-positive spans, 84 are citations, 46 quotations and 47 propositions. We checked a random 50 of the 177 against the opinions ([false-positive audit](track-c-fp-audit.md)). In 29 of them (58%), the brief really is wrong and the dataset does not label it. 7 are substantive: an overstated holding, or a quotation that is not in the cited case. 22 are minor: a changed word in a quotation, a pincite one page off, a reporter-page typo. In 3 (6%), the agent found the labelled error but returned a different span. In 11 (22%), the agent was wrong: 5 over-strict, 6 misreadings. In 7 (14%), it was misled by a CAP gap or a `cite` bug. Counting the first two groups as correct, precision would be about 87% (95% CI 82 to 91%), or 92% once the corpus and tool problems are fixed. This is not comparable to the paper's numbers, whose agents' false positives were not audited. The audit is one LLM annotator, not a lawyer. The clean excerpts are therefore not error-free, and precision on them measures agreement with the labels more than accuracy.
- **Gaps in CAP.** In the test run, 15 false positives come from `cite` saying "the volume is in the corpus, so no case is reported at this citation" for a page that falls in a gap of the CAP volume. For example, 10 A.3d jumps from page 744 to page 897, so the real AGV Sports v. Protus, 10 A.3d 745, looks fabricated. The same message helped find 16 true positives. Gaps are common even in the federal reporters: CAP's F.3d is missing about 19,000 pages in 1,112 gaps. Within a complete stretch of a volume, cases are contiguous (99.8% of gaps between F.3d cases are 0 or 1 page). So a page that falls inside no case is missing from the corpus, which does not show the case is absent. The audit also found a `cite` bug. When a parallel citation (S. Ct. or L. Ed. 2d) had no exact match, `cite` compared its page with the case's U.S. Reports page range. So "132 L. Ed. 2d 854" (a cert denial) was reported as "inside" Rosenberger, 515 U.S. 819-899.

## Changes after the audit (train split)

Three changes, tested on 120 random excerpts of the train split (seed 20261210; 74 with errors, 46 clean), not on the test split:

1. **`cite` reports missing pages.** For a page in a gap it names the missing pages and the cases on either side, and says the citation cannot be checked; likewise for pages before the first or after the last case the corpus holds. It no longer range-checks a page of a parallel reporter against the primary reporter's pages; it says the pincite cannot be checked there.
2. **Precision guidance in the agent's instructions.** Do not flag differences of capitalisation, punctuation or spacing in a quotation; a short form or small misspelling of the right case's name; quotations of a statute, the record or a party's brief; or a fair summary of the opinion. Do flag a proposition the opinion contradicts or does not address, or a holding stated more broadly than decided. The instructions also warn that PDF footnotes, marked `{n}`, can interrupt a sentence.
3. **Pincite span** (`-T pincite_span=true`). When the only error is a wrong pincite, return the citation with the pincite, not the sentence. This is how the dataset labels it.

| Train sample (120) | P | R | F1 | Recall, each error once | F1, each error once | Clean excerpts flagged | False-positive spans | Tokens per excerpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 as run on test | 62.5 | 94.1 | 75.1 | 92.1 | 74.5 | 18 / 46 | 57 | 265k |
| + changes 1 and 2 | 69.2 | 89.1 | 77.9 | 88.1 | 77.5 | 12 / 46 | 40 | 250k |
| + change 3 | 71.7 | 90.1 | 79.8 | 89.1 | 79.4 | 11 / 46 | 36 | 218k |

Against the first row (paired bootstrap over excerpts, 95% CI):

| Comparison | Precision | F1, each error once | Recall, each error once |
|---|---|---|---|
| Changes 1 and 2 | +6.7 [+1.7, +13.0] | +3.1 [-1.7, +8.5] | -4.0 [-9.7, +2.0] |
| All three | +9.2 [+3.9, +15.4] | +5.0 [+0.1, +10.7] | -3.0 [-9.1, +3.4] |

By error type, wrong-pincite recall rose from 77% to 92%, while recall on case-name mismatches fell from 93% to 80%, and on misrepresentations from 95% to 84%. Of the labelled errors the new version no longer finds:
- Two sit in pages CAP lacks (Nugent at 184 A.2d 786; and 134 F.3d 368, which CAP's F.3d skips from page 361 to 387). The old message reported these as absent. That produced right answers for the wrong reason, which we do not want.
- Two are Georgia S.E.2d citations, a volume not in the corpus under either version.
- The other three are misrepresentations: in two, the agent flagged a different error in the same passage; in one, it judged the proposition supported.

It also finds four labelled errors the old version missed (three wrong pincites and one misrepresentation).

These are single runs of a sampled model, and the CIs cover the choice of excerpts, not run-to-run variation.

## Test rerun with the changes (A3 v2)

All three changes, run once on the full test split. This is the first time the changed version saw the test split.

| Test split (390) | P | R | F1 | Recall, each error once | F1, each error once | Clean excerpts flagged | False-positive spans | Tokens per excerpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 64.3 | 96.4 | 77.1 | 89.7 | 74.9 | 68 / 173 | 177 | 248k |
| A3 v2 | 69.7 | 89.1 | 78.2 | 83.4 | 76.0 | 50 / 173 | 128 | 244k |

v2 minus A3, paired bootstrap over excerpts (95% CI): precision +5.4 [+2.1, +8.7]; F1 +1.1 [-2.2, +4.3]; F1 counting each error once +1.0 [-1.9, +4.0]; recall counting each error once -6.3 [-10.3, -2.5].

The test split confirms the trade the train sample showed. Precision rises, with 49 fewer false-positive spans and 18 fewer clean excerpts flagged. Recall falls by more than it did on train, so F1 is flat. Wrong-pincite recall rose (73% → 76%), and case-name recall fell most (98.5% → 73.5%). Of the 16 excerpts where v2 misses a case-name error that A3 found:
- **8 cite pages or volumes CAP lacks** (for example, "Sprague v. General Motors Corp., 688 F.2d 816", whose pages are missing from CAP's volume). v2 now calls these unverified, as instructed. A3 flagged them because `cite` said no case was there. Several are names of real cases at other citations (In re Slimick, Sprague, Conley v. Gibson), so a name search would have caught them. The prompt does not yet ask for one.
- **7 are misspelled names** of the right case: "Fuentes v. Shervin" (Shevin), "Torrao" (Torraco), "Plyer v. Doe" (Plyler), "Bonano" (Bonanno), "Roadway Express v. Pipe" (Piper), "Shenago" (Shenango), "Gieg v. DRR" (DDR). LePhantomCite labels these as case-name mismatches. Change 2 told the agent not to flag a small spelling difference, so it reported each one and did not flag it. The audit had counted such misspellings as real minor errors (group A2), so this part of change 2 contradicted the audit as well as the labels.
- 1 the agent left unchecked when its step budget ran out.

## Finding: the labels cannot tell injected errors from the briefs' own

We tried to recover the misspelt names, on the train sample only, by adding two options:
- `misspelt_names`: flag a misspelt party name even when the citation points to the right case.
- `gap_names`: when the cited pages are missing from CAP, search by name, and flag the citation if the named case exists but no decision of it fits the citation's court and year.

| Train sample (120) | P | Recall, each error once | F1, each error once | Case-name recall | Clean excerpts flagged | False-positive spans |
|---|---:|---:|---:|---:|---:|---:|
| v2 | 71.7 | 89.1 | 79.4 | 80.0 | 11 / 46 | 36 |
| v2 + both options | 64.5 | 88.1 | 74.5 | 93.3 | 15 / 46 | 50 |
| v2 + both options, `gap_names` narrowed to distinctive names | 65.0 | 88.1 | 74.8 | 86.7 | 17 / 46 | 50 |

F1 counting each error once, against v2: -4.9 [-9.4, -0.4] and -4.6 [-8.4, -0.8]. Case-name recall rises, but precision falls back to near the first version's.

The new false positives are the same in both runs, so they come from the instruction, not from sampling. Most are real errors that the original authors made and the dataset does not label:
- misspelt names ("Scaliet" for Scallet, "Bennafied" for Bennafield, "Skyv" for Skyy, "Stuhlberg" for Stuhlbarg);
- a wrong court ("835 F.2d 305 (D. D.C. 1987)" is a D.C. Circuit decision);
- a wrong year ("262 U.S. 710 (1922)" was decided in 1923).

Told that misspelt names count, the agent became strict about every detail of a citation.

So LePhantomCite labels a misspelt name as a case-name mismatch when the dataset injected it, and as no error when the brief's author made it. No checker can tell the two apart from the text. Whether a system flags such details or ignores them, it loses on one side: v1 flagged them and lost precision; v2 ignored them and lost recall (the 7 test excerpts above). Scores on citation details therefore measure agreement with the injection process, not accuracy. The false-positive audit points the same way: 22 of 50 sampled false positives were real minor errors. A fairer benchmark would label the original briefs' errors too, or score citation-form errors (spelling, court, year) separately from substantive ones.

The CAP gaps are a coverage limit of the corpus, not a labelling issue. A name search does find the real case for the gap citations we checked (Sprague v. General Motors is a 6th Cir. case, In re Slimick is at 928 F.2d 304, Conley v. Gibson at 355 U.S. 41), but `gap_names` was not tested on its own.

We stopped here rather than tune further against these labels. v2 is the reported system. Both options stay in the code, off by default (`-T misspelt_names=true`, `-T gap_names=true`), and neither was run on the test split.

- **Cost.** About 12.3 commands per excerpt, against 12.9 for A3 by the same count. 18 excerpts needed the forced final answer, against 23. 75 minutes with 8 in parallel.

## One standard for typos (relabelled)

The finding above calls for one rule for misspelt case names, applied to the injected misspellings and the briefs' own alike. There are two consistent rules, and the code supports both (`-T typos=...` for new runs, `scripts/rescore_us_cite.py --typos ...` for old logs, without calling the model):

- **`optional`**: a misspelt name of the right case is not a hallucination, since the citation is real and points to the case meant. Every such name is optional, like the briefs' own errors the dataset already marks optional: flagging one is neither rewarded nor penalised.
- **`errors`**: every misspelt name is a case-name mismatch, whoever made it.

`labelled` (the default) keeps the dataset's labels, as the paper does.

Both rules need the misspellings found on both sides, independently of any system's output:
- **Injected.** We looked up all 68 case-name labels of the test split in CAP and checked each by hand. 8 give a real citation to the right case with a misspelt name: Bonano (Bonanno v. Thomas), Plyer (Plyler v. Doe), Fuentes v. Shervin (Shevin), Roadway Express v. Pipe (Piper), Sims v. Aherns (Ahrens, not in CAP), Gieg v. DRR (DDR), Against Smog & Pollution v. Shenago (Group Against Smog & Pollution v. Shenango), and the short form Torrao (Torraco v. Maloney). The other 60 are different cases: the name or the citation was swapped. None of the train sample's 15 case-name labels is a misspelling.
- **The briefs' own.** For every citation in the test split and the train sample that CAP holds, we compared the party names in the text before it with the case CAP has there, and checked the near-misses by hand. The test split has 3, none labelled: Glaser (Glaeser v. Acacia Mut. Life Ass'n), Vandembark (Vandenbark v. Owens-Illinois Glass Co.) and Mikes v. Strauss (Straus). The train sample has 5: Stuhlberg (Stuhlbarg), Bennafied (Bennafield), Elf Autochem (Atochem), Scaliet (Scallet) and "Skyv I" (Ets-Hokin v. Skyy Spirits). This only finds misspellings at citations CAP holds, so a few may be missed.

Test split (390), F1 counting each error once, with case-name recall in brackets:

| Rule | B0 | A3 | A3 v2 | v2 minus A3 (95% CI) |
|---|---:|---:|---:|---|
| `labelled` (dataset) | 50.5 (72.1) | 74.9 (98.5) | 76.0 (73.5) | +1.0 [-1.9, +4.0] |
| `optional` | 50.4 (76.7) | 74.6 (98.3) | 76.8 (83.3) | +2.2 [-0.5, +5.0] |
| `errors` | 50.4 (70.4) | 75.2 (98.6) | 75.6 (70.4) | +0.4 [-2.6, +3.4] |

Paper-style F1 (predictions counted, not gold spans) for B0, A3 and v2: 50.9, 76.9 and 79.1 under `optional`; 50.8, 77.3 and 77.9 under `errors`.

Train sample (120), F1 counting each error once:

| Rule | A3 as run on test | v2 | v2 + both options | v2 + both options, narrowed |
|---|---:|---:|---:|---:|
| `labelled` | 74.5 | 79.4 | 74.5 | 74.8 |
| `optional` | 75.9 | 79.4 | 76.1 | 76.4 |
| `errors` | 76.9 | 77.7 | 77.0 | 77.3 |

What changes:
- **Under `optional`**, v2 gains most, since it had stopped flagging misspellings. On test, its case-name recall rises from 73.5% to 83.3%. Of its 10 remaining case-name misses, 9 cite pages that CAP lacks: 8 fall in gaps of volumes it holds, and 1 is in a Georgia volume it does not hold. In the 10th, the agent caught the swap but returned the citation ("216 F.3d 659, 667") where the label is the name ("Vela v. City of Houston"). So under this rule, what remains of the case-name gap is corpus coverage.
- **Under `errors`**, the versions that flag misspellings catch up. A3 flagged 2 of the test split's 3 own misspellings, and v2 none. On train, the `misspelt_names` runs tie with v2 (77.0 and 77.3 against 77.7), where under the dataset's labels they were 4.6 to 4.9 points behind. Their remaining extra false positives are the briefs' wrong courts and years, which no rule here covers.
- **Either way**, v2 is not worse than any other version. Its lead over A3 on test is within noise under every rule. The rules move F1 by at most about 1 point, because misspellings are few: 11 in the test split, 5 in the train sample.

The two rules ask different things of a checker: `optional` asks whether the citation is real, and `errors` asks whether it is written correctly. We report `labelled` in the main table for comparison with the paper, and `optional` as our preferred reading, since a misspelt name of a real case is not a hallucination. Wrong courts and years in the briefs remain unlabelled; extending the rules to them would take a pass like the one above over every citation's court and year.

## Run-to-run variance and a CourtListener fallback

**Variance.** We ran v2 a second time on the full test split, with the same settings and a fresh model cache (`-T replicate=1`). F1 counting each error once was 77.6 under the dataset's labels (first run 76.0), 78.5 under `optional` (76.8) and 77.6 under `errors` (75.6). Second minus first run: +1.7 [-0.8, +3.9], +1.7 [-0.7, +3.9] and +1.9 [-0.4, +4.2]. Precision moved by 1.8 points and the false-positive spans from 128 to 118. A difference of 1 to 2 points between two single runs, such as v2 against A3, is therefore within what rerunning the same system gives.

**CourtListener for CAP's gaps.** Under `optional`, 9 of v2's 10 remaining case-name misses cite pages CAP lacks. CAP's export leaves out, for example, the pages of tables of decisions without opinion. We looked up every first-page citation in LePhantomCite that CAP cannot resolve (655 of them) with CourtListener's citation-lookup API, which returns the cases it has at a citation, with names and dates but no text. 244 resolve to one or more cases. 266 are valid citations with no case at CourtListener either (183 of them Westlaw citations, which it does not index). 145 have reporters that do not exist. With `-T courtlistener=true`, when CAP has nothing at a citation, `cite` adds what CourtListener has there, and the prompt gains one sentence: if CourtListener lists cases at the citation and none is the case named, flag it; if neither database has a case there, the citation is unverified. Nothing else changes, and with the option off the v2 prompt is unchanged. The lookup results are in `data/courtlistener/lookup.json` and `indexes/us-courtlistener.sqlite` (not in the repository; built with `.venv/bin/python -m legal_agent.data.courtlistener`, which needs a free `COURT_LISTENER_API_KEY`, in about 14 minutes).

We ran it once on the train sample and then once on the test split. Test split (390):

| Rule | v2 | v2, second run | v2 + CourtListener | Minus v2 (95% CI) | Minus second run (95% CI) |
|---|---:|---:|---:|---|---|
| `labelled`, F1 each error once (case-name recall) | 76.0 (73.5) | 77.6 (76.5) | 78.2 (85.3) | +2.3 [+0.0, +4.5] | +0.6 [-1.9, +3.1] |
| `optional` | 76.8 (83.3) | 78.5 (85.0) | 79.1 (96.7) | +2.3 [+0.0, +4.6] | +0.6 [-1.9, +3.1] |
| `errors` | 75.6 (70.4) | 77.6 (74.6) | 77.9 (81.7) | +2.3 [+0.0, +4.5] | +0.3 [-2.2, +2.9] |

Paper-style P / R / F1 under the dataset's labels: 70.6 / 93.1 / 80.3, with 128 false-positive spans and 48 of 173 clean excerpts flagged.

F1 barely moves beyond run-to-run variance, but the effect is where it should be. Splitting the test split by whether `cite` ever showed CourtListener output (under `optional`):

| Excerpts | v2 | v2, second run | v2 + CourtListener |
|---|---|---|---|
| CourtListener shown (99): case-name errors found | 26 / 35 | 26 / 35 | 35 / 35 |
| all errors found | 78 / 104 | 83 / 104 | 92 / 104 |
| false-positive spans | 36 | 34 | 36 |
| Not shown (291): all errors found | 198 / 219 | 197 / 219 | 198 / 219 |
| false-positive spans | 92 | 83 | 92 |

Where CourtListener was shown, the agent found all 35 case-name errors, 9 more than either v2 run, at no cost in false positives. Elsewhere the run is indistinguishable from v2. On the train sample (120) the overall effect was also within noise (F1 each error once 78.4 against 79.4, -1.0 [-5.1, +3.0]), because it has few such citations: in the 29 excerpts where CourtListener was shown, the agent found 3 more errors (Wilshin v. State, 134 F.3d 368, 88 S.E.2d 198) and made one fewer false positive, and every new false positive came from excerpts where it was not shown. Under `optional`, case-name recall on test is now 96.7%, against A3's 98.3%, with precision 6.6 points above A3's (70.6 against 64.0): the case-name recall v2 had lost is recovered without giving back its precision.

CourtListener lists names and dates only, so the fallback cannot check quotations, propositions or pincites at the missing pages; those remain unverified. Downloading the opinions' text would close that too, but the API allows 125 such requests a day.
