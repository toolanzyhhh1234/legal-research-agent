# Legal Research Agent

I built this agent to check citations in US legal briefs. It reads court opinions to spot invented cases, wrong page numbers, misquotes and unsupported claims.

## How well does it work?

On 390 LePhantomCite test excerpts, Muse Ember 1.1 scored **51.0% F1 without tools and 77.1% with citation lookup**. F1 balances precision and recall.

![LePhantomCite F1. Muse Ember 1.1 scored 51.0% without tools, 77.1% with lookup, 78.2% after revision and 80.3% with CourtListener. External reports scored Verity with Opus 4.8 at 72.5%, Claude Code with Opus 4.8 at 68.8% and BOED with GPT-5 at 55.0%.](docs/assets/us-citation-f1.svg)

External scores come from the [benchmark paper](https://arxiv.org/pdf/2606.21155v3#page=9) and [Verity’s developer](https://www.texastowinglawyer.com/blog/same-engine-garage-build-a-solo-lawyers-citation-checker-on-princetons-ai-benchmark). Models, prompts and case sources differ, so the scores can’t isolate the effect of the harness.

I refined the agent after reviewing test errors. The **80.3%** run still flagged **48 of 173 excerpts labelled clean**. [Full comparison and limitations](docs/results/us-citations.md#external-comparisons)

## Try it offline

Run this from the project root with Python 3.12+ and SQLite. No API key or downloads needed.

```bash
PYTHONPATH=src python3 examples/cite.py
```

The fictional opinion spans pages 100–104. The demo finds page 102 and flags page 109.

[Setup and evaluations](docs/evaluations.md) · [Australian experiments](docs/evaluations.md#retrieval-without-a-model) · [Contributing](CONTRIBUTING.md)

Research prototype. This project does not provide legal advice. [Apache 2.0](LICENSE) · [Data sources and terms](docs/data.md)
