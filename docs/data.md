# Data sources and terms

[Project overview](../README.md) · [Evaluation guide](evaluations.md)

The repository includes loaders, scoring code and research notes. The datasets, full opinions, generated indexes, lookup responses and run logs stay outside the source distribution. The audit and tests contain selected examples. Each source has its own terms, separate from the project code.

| Track | Source | Use in this project |
| --- | --- | --- |
| C | Liu, Stammbach and Henderson, [LePhantomCite](https://huggingface.co/datasets/ai-law-society-lab/Legal_Phantom_Citation) | US appellate excerpts and labelled error spans under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [audit](results/track-c-fp-audit.md) includes excerpts and annotations. Optional scoring rules change how spelling errors count. |
| C | Harvard Law School Library, [Caselaw Access Project](https://static.case.law/) | Reporter volumes converted to Markdown with page markers and a SQLite citation catalogue. |
| C | Free Law Project, [CourtListener citation lookup](https://www.courtlistener.com/help/api/rest/citation-lookup/) | Optional case names, dates and citations for gaps in the local catalogue. |
| A | Isaacus, [Legal RAG Bench](https://huggingface.co/datasets/isaacus/legal-rag-bench) | Questions and passages from the Judicial College of Victoria’s Criminal Charge Book. The dataset card lists CC BY-NC-SA 4.0 in its metadata and CC BY-NC 4.0 in the licence section. Both specify non-commercial use. Check with the publisher before reuse if the distinction matters. |
| B | Isaacus, [Open Australian Legal Corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus) | Legislation and decisions exported as Markdown, split into chunks and indexed. Review the collection licence and the terms for the original documents. |
| B | Isaacus, [Open Australian Legal QA](https://huggingface.co/datasets/isaacus/open-australian-legal-qa) | Generated questions matched to documents in the local subset. The development sample favours questions with substantial text overlap. |

## Storage and privacy

- Hugging Face stores downloads in its own cache. The loaders use upstream defaults, so later downloads may differ from the snapshots described in the results.
- The project writes derived files to `data/`, SQLite databases to `indexes/` and run outputs to `logs/`. Changing a dataset does not automatically invalidate existing indexes. Use a fresh checkout for an independent build.
- The model and judges may receive questions, retrieved passages, answers and tool output. CourtListener receives citation strings when you build its optional index. Keep confidential material out of these runs.
- Inspect caches responses and saves transcripts. Keep `.env`, caches, logs and generated data private. Before sharing a bug report, replace real inputs with a small fictional example.
