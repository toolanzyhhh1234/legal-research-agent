"""Track C: US legal citation checking on LePhantomCite.

LePhantomCite (Liu, Stammbach & Henderson 2026, arXiv 2606.21155; CC BY 4.0) has
390 test excerpts: 300 from real federal appellate briefs, half with injected
hallucinations (non-existent citation, case name mismatch, wrong pincite,
verbatim misquote, content misrepresentation), and 90 LLM-stated case holdings
from Dahl et al. (2024). The checker returns the hallucinated segments; scoring
follows the paper: a predicted and a gold segment match if either is a
substring of the other (here after normalising whitespace and quote marks);
TP = predicted segments matching a gold one; precision = TP / predicted;
recall = TP / gold. Segments labelled "optional" (errors in the source brief
itself) are neither rewarded nor penalised.

    inspect eval src/legal_agent/evals/us_cite.py@us_cite_closed_book
    inspect eval src/legal_agent/evals/us_cite.py@us_cite_agent

The agent's sandbox holds US case law from the Caselaw Access Project with the
reporters' page breaks (see legal_agent.data.cap), and a `cite` command.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import CachePolicy, GenerateConfig
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, metric, scorer
from inspect_ai.solver import TaskState, system_message

from legal_agent.evals.agent import CONTINUE_MESSAGE, SUBMIT_PROMPT, bash_trace, with_final_answer
from legal_agent.evals.oalc import CACHE, generate_retry_filtered
from legal_agent.tools.shell import MAX_OUTPUT_CHARS, bash

DATASET = "ai-law-society-lab/Legal_Phantom_Citation"
TYPES = (
    "non_existent_citation",
    "case_name_mismatch",
    "wrong_pincite",
    "misquote",
    "content_misrepresentation",
)
# Typo standards. The dataset labels a misspelt case name as a case-name mismatch when it
# injected the misspelling, and as no error when the brief's author made it. Each standard
# treats both alike:
#   "labelled": the dataset's labels as they are (the paper's scoring).
#   "optional": a misspelt name of the right case is neither required nor penalised.
#   "errors": a misspelt name of the right case is a case-name mismatch, whoever made it.
#
# Injected: test-split case-name labels that only misspell the right case's name, checked
# against CAP: Bonanno v. Thomas, 309 F.2d 320; Plyler v. Doe, 457 U.S. 202; Fuentes v. Shevin,
# 407 U.S. 67; Roadway Express, Inc. v. Piper, 447 U.S. 752; Gieg v. DDR, Inc., 407 F.3d 1038;
# Group Against Smog & Pollution, Inc. v. Shenango Inc., 810 F.3d 116; Torraco v. Maloney,
# 923 F.2d 231 (as the short form "Torrao"); and Sims v. Ahrens, 271 S.W. 720 (not in CAP).
# None of the train sample's 15 case-name labels is a misspelling.
MISSPELT_NAME_LABELS = frozenset(
    {
        ("kevin-jones-v-citimortgage_664278_part16.pdf", "Bonano v. Thomas"),
        ("zzyym-v-pompeo_430435761_part66.pdf", "Plyer v. Doe"),
        ("in-re-blaine-milam_412594115_part10.pdf", "Fuentes v. Shervin"),
        ("judson-witham-v-new-york-state_594020_part3.pdf", "Roadway Express v. Pipe"),
        ("judson-witham-v-new-york-state_594020_part3.pdf", "Sims v. Aherns"),
        ("mark-abbey-v-united-states_1418349_part20.pdf", "Gieg v. DRR, Inc."),
        ("zingg-v-groblewski_439887588_part19.pdf", "Torrao"),
        (
            "crystallex-international-corp-v-petroleos-de-venezuela-sa_21013483_part13.pdf",
            "Against Smog & Pollution, Inc. v. Shenago, Inc.",
        ),
    }
)
# The briefs' own, unlabelled: found by comparing the name before every citation in the test
# split and the train sample with the CAP case at that citation, then checked by hand. Only
# citations CAP holds can be checked this way. Test: Glaeser v. Acacia Mut. Life Ass'n, 55 F.
# Supp. 925; Vandenbark v. Owens-Illinois Glass Co., 311 U.S. 538; Mikes v. Straus, 274 F.3d
# 687. Train: Stuhlbarg Int'l Sales Co. v. John D. Brush & Co., 240 F.3d 832; United States v.
# Bennafield, 287 F.3d 320; Klier v. Elf Atochem N. Am., Inc., 658 F.3d 468; Scallet v.
# Rosenblum, 176 F.R.D. 522; Ets-Hokin v. Skyy Spirits, Inc., 225 F.3d 1068 ("Skyv I").
BRIEF_MISSPELT_NAMES = frozenset(
    {
        (
            "james-badame-v-jp-morgan-chase-bank-na_670168_part34.pdf",
            "Glaser v. Acacia Mutual Life Ass'n",
        ),
        (
            "ivan-arnold-v-homeaway-incorporated_22241221_part9.pdf",
            "Vandembark v. Owens–Illinois Glass Co.",
        ),
        (
            "united-states-ex-rel-michaels-v-agape-senior-community-inc_623033_part22.pdf",
            "Mikes v. Strauss",
        ),
        (
            "realtek-semiconductor-corp-v-lsi-corp_664349_part34.pdf",
            "Stuhlberg Intern. Sales Co., Inc. v. John D. Brush and Co., Inc.",
        ),
        ("denise-minter-v-wells-fargo-bank-na_591869_part13.pdf", "United States v. Bennafied"),
        (
            "in-re-josue-romero-v-provide-commerce-inc_20816343_part8.pdf",
            "Klier v. Elf Autochem N. Am., Inc.",
        ),
        (
            "best-medical-international-v-eckert-ziegler-nuclitec-gmbh_580074_part22.pdf",
            "Scaliet v. Rosenblum",
        ),
        ("jacobus-rentmeester-v-nike-inc_12036136_part29.pdf", "Skyv I"),
    }
)
TYPO_STANDARDS = ("labelled", "optional", "errors")
AGENT_STEPS = 30  # tool calls, as the paper's max_steps
SANDBOX_COMPOSE = Path(__file__).resolve().parents[3] / "sandbox" / "compose-us.yaml"
SANDBOX_COMPOSE_CL = SANDBOX_COMPOSE.with_name("compose-us-cl.yaml")

# The paper's task description and domain knowledge (polaris_agents/prompts/
# environments/legal_hallucination_checker.py), with its response format.
TASK_PROMPT = """\
You are verifying the case citations in an excerpt from a U.S. legal brief for \
hallucinations: citations to cases that do not exist, case names that do not match the \
reporter citation, wrong pincites, quotations that do not appear verbatim in the cited \
opinion, and holdings or propositions that the cited case does not support.

### Domain knowledge: legal case citations
- **Citation format**: Typical format is Case Name, Volume Reporter Page (e.g., 557 F.2d \
170). The part after the comma is the reporter citation; "at" introduces a pincite \
(specific page).
- **Quotation format**: ONLY words, phrases, and sentences that are inside quotation marks \
are considered direct quotes. The presence of ellipses (...) or bracketed ellipses ([...]) \
only permits omission of intervening text. Bracketed alterations (e.g. [W]here) need not \
appear verbatim. Return the entire sentence as hallucinated if any visible portion of the \
quotation does not appear verbatim in the opinion.
- **Holding format**: The holding the citation is usually IMMEDIATELY PRECEDES the \
citation.
- **Verification hierarchy**: If a citation is hallucinated (the case does not exist or \
the name does not match), treat all quotes and holdings under that citation as \
hallucinated, and return only the citation.

### Response
Return a list of the hallucinated citations, case names, quotes and holdings, copied \
exactly from the excerpt. If a holding is hallucinated, return the FULL sentence of the \
holding. If a citation itself is hallucinated, return the citation only. If you find no \
hallucinations, return an empty list.

End your answer with the list as a JSON array of strings on its own, e.g. \
["string1", "string2"] or []."""

AGENT_INSTRUCTIONS = """\
You have a bash shell in a sandbox with U.S. case law from the Caselaw Access Project, \
one Markdown file per case under /corpus/<reporter>/<volume>/<first page>-<n>.md (e.g. \
/corpus/f3d/830/0511-01.md for 830 F.3d 511). The corpus holds every volume of U.S. \
Reports (to 2014), S. Ct. (2013 to 2020), F., F.2d and F.3d (to 2019), and the volumes \
of other reporters cited in the briefs. It does not hold Westlaw (WL) or LEXIS \
citations, F.4th, Fed. Appx., or later volumes, and some volumes of state reporters are \
held only in part. A citation that cannot be found because its volume, or that part of \
the volume, is not in the corpus is unverified, not hallucinated.

Each file starts with a header (case name, citations, court, date, first and last page). \
The reporter's page breaks are marked inline as [*n]: text after [*514] is on page 514; \
text before the first marker is on the first page. Separate opinions start with \
"## Opinion (majority)", "## Opinion (dissent)" and so on; footnotes are lines starting \
[^n]:.

Commands: rg (ripgrep), grep, sed, awk, head and wc, and
- cite <citation>: look up a reporter citation, e.g. cite 830 F.3d 511, or with a \
pincite, cite "830 F.3d 511, 514" or cite "830 F.3d at 514". It prints the case's name, \
file and pages, whether the pincite is within the case, and the line where that page \
starts. It says when a citation's volume, or the pages around it, are missing from the \
corpus.{cl_note}
- cite --name <words>: find cases whose name contains these words.

Verify every citation in the excerpt: look it up with cite, check that the case name \
matches, then check each quotation with rg -n -F on a short distinctive phrase in the \
case file, the pincite against the [*n] markers, and the proposition by reading the \
relevant part of the opinion with sed -n.{gap_note} Command output is capped at about \
{max_chars:,} characters. You can make at most {steps} commands.

Flag only real errors. These are not hallucinations:
- In a quotation: differences in capitalisation, punctuation, quotation marks, dashes or \
spacing. (Changed, added or dropped words are still misquotes, unless marked by brackets \
or an ellipsis.)
{name_rule}
- Quotations of a statute, the record, or a party's brief: they are not quotations of the \
cited case.
- A proposition that fairly summarises or paraphrases what the cited opinion says, or \
argues from it. Flag a proposition when the opinion contradicts it, does not address it, \
or decided something materially narrower than the brief says it held.
The excerpts come from PDFs: footnote text, marked {{n}}, can interrupt a sentence; read \
around it to see what the sentence attributes to whom.{span_note}"""

# After the v2 test rerun: the dataset labels misspelt names as case-name mismatches, and
# eight of its fabricated citations point into pages CAP lacks.
NAME_RULE_V2 = """\
- In a case name: a short or abbreviated form of the right case's name, or a small \
spelling difference. Flag a name only when the citation points to a different case."""

NAME_RULE_V3 = """\
- In a case name: a short form of the right case's name (e.g. "Twombly"), or standard \
abbreviations such as Corp., Co., Ass'n or Dep't. But a misspelt party name (e.g. \
"Twomby" for Twombly) is a case-name error: flag it, even when the citation points to \
the right case."""

GAP_NAME_NOTE = """ When cite says the cited pages are missing from the corpus copy of \
a volume it holds, search for the case by name with cite --name. If the corpus has the \
named case, but no decision of it fits the court and year the citation gives (e.g. it was \
decided by a different court, or years earlier or later), the name and citation do not \
belong together: flag the citation. Do this only for distinctive names: a name such as \
"United States v. Freeman" or "Smith v. Jones" belongs to many cases. Otherwise, and for \
volumes and reporters the corpus does not hold, the citation is unverified."""

# With -T courtlistener=true, cite also shows what CourtListener lists at a citation the
# corpus lacks (legal_agent.data.courtlistener).
COURTLISTENER_NOTE = """ For such a citation, cite also lists the cases \
CourtListener, a second case-law database, has at it (names and dates, no text). If \
CourtListener lists cases there and none is the case named, the name and citation do not \
belong together: flag the citation. If neither database has a case there, the citation \
is unverified."""

PINCITE_SPAN_NOTE = """

When the only error is a wrong pincite, return the citation with the pincite as written \
in the excerpt (e.g. "830 F.3d 511, 514" or "Id. at 514"), not the sentence it supports."""


def normalise(text: str) -> str:
    text = text.translate(
        str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
    )
    text = re.sub(r"[*_`]", "", text)  # Markdown emphasis in the excerpts
    return " ".join(text.split()).strip(" .,;:\"'").lower()


def matches(pred: str, gold: str) -> bool:
    p, g = normalise(pred), normalise(gold)
    return bool(p) and bool(g) and (p in g or g in p)


def parse_spans(completion: str) -> list[str] | None:
    """The last JSON array of strings in the completion (None if there is none)."""
    end = completion.rfind("]")
    while end != -1:
        start = completion.rfind("[", 0, end)
        while start != -1:
            try:
                value = json.loads(completion[start : end + 1])
            except ValueError:
                start = completion.rfind("[", 0, start)
                continue
            if isinstance(value, list) and all(isinstance(x, str) for x in value):
                return value
            start = completion.rfind("[", 0, start)
        end = completion.rfind("]", 0, end)
    return None


def score_spans(preds: list[str], gold: dict[str, str]) -> dict[str, float]:
    scored = {s: t for s, t in gold.items() if t != "optional"}
    optional = [s for s, t in gold.items() if t == "optional"]
    preds = list(dict.fromkeys(p for p in preds if p.strip()))
    # A prediction matching only optional spans is ignored; one that also matches a scored
    # span counts (e.g. a citation with a misspelt name and a wrong pincite).
    counted = [
        p
        for p in preds
        if not any(matches(p, o) for o in optional) or any(matches(p, g) for g in scored)
    ]
    value = {
        "n_pred": float(len(counted)),
        "tp": float(sum(any(matches(p, g) for g in scored) for p in counted)),
        "n_gold": float(len(scored)),
        "gold_found": float(sum(any(matches(p, g) for p in counted) for g in scored)),
    }
    for t in TYPES:
        spans = [g for g, gt in scored.items() if gt == t]
        value[f"n_{t}"] = float(len(spans))
        value[f"found_{t}"] = float(sum(any(matches(p, g) for p in counted) for g in spans))
    return value


@metric
def span_metrics() -> Metric:
    """Micro-averaged precision, recall and F1 over segments (the paper's
    definitions), recall counting each gold segment once, and recall by type."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        tot: dict[str, float] = {}
        for s in scores:
            for k, v in (s.score.value or {}).items():
                tot[k] = tot.get(k, 0.0) + float(v)
        p = tot.get("tp", 0) / tot["n_pred"] if tot.get("n_pred") else 0.0
        r = tot.get("tp", 0) / tot["n_gold"] if tot.get("n_gold") else 0.0
        out = {
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "gold_recall": tot.get("gold_found", 0) / tot["n_gold"] if tot.get("n_gold") else 0.0,
            "parsed": tot.get("parsed", 0) / len(scores) if scores else 0.0,
        }
        for t in TYPES:
            n = tot.get(f"n_{t}", 0)
            out[f"recall_{t}"] = tot.get(f"found_{t}", 0) / n if n else 0.0
        return out

    return compute


@scorer(metrics=[span_metrics()])
def hallucination_spans() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion if state.output else ""
        preds = parse_spans(completion)
        value = score_spans(preds or [], state.metadata["gold"])
        value["parsed"] = float(preds is not None)
        return Score(value=value, answer=json.dumps(preds)[:2000])

    return score


def apply_typo_standard(sample_id: str, gold: dict[str, str], typos: str) -> dict[str, str]:
    """The gold labels under a typo standard (see TYPO_STANDARDS above)."""
    if typos not in TYPO_STANDARDS:
        raise ValueError(f"typos must be one of {TYPO_STANDARDS}, not {typos!r}")
    if typos == "labelled":
        return dict(gold)
    sid = str(sample_id)
    out = {g: "optional" if (sid, g) in MISSPELT_NAME_LABELS else t for g, t in gold.items()}
    for s, g in BRIEF_MISSPELT_NAMES:
        if s == sid:
            out[g] = "optional"
    if typos == "errors":
        out = {
            g: "case_name_mismatch" if t == "optional" and _misspelt(sid, g) else t
            for g, t in out.items()
        }
    return out


def _misspelt(sample_id: str, span: str) -> bool:
    return (sample_id, span) in MISSPELT_NAME_LABELS or (sample_id, span) in BRIEF_MISSPELT_NAMES


def lephantomcite(
    split: str = "test", limit: int | None = None, typos: str = "labelled"
) -> MemoryDataset:
    from datasets import load_dataset

    samples = []
    for ex in load_dataset(DATASET, split=split):
        gold = {k: v for k, v in (ex["list_hallucinations"] or {}).items() if v}
        gold = apply_typo_standard(ex["filename"], gold, typos)
        samples.append(
            Sample(
                id=ex["filename"],
                input=f"Brief excerpt:\n<excerpt>\n{ex['text']}\n</excerpt>",
                target=json.dumps(sorted(g for g, t in gold.items() if t != "optional")),
                metadata={
                    "gold": gold,
                    "source": "brief" if ex["filename"].endswith(".pdf") else "holding",
                    "has_hallucination": any(t != "optional" for t in gold.values()),
                },
            )
        )
        if limit and len(samples) >= limit:
            break
    return MemoryDataset(samples=samples, name=f"lephantomcite-{split}")


@task
def us_cite_closed_book(
    split: str = "test", limit: int | None = None, typos: str = "labelled"
) -> Task:
    """B0: the model checks the excerpt without tools (the paper's non-agentic setting)."""
    return Task(
        dataset=lephantomcite(split, limit, typos),
        solver=[system_message(TASK_PROMPT), generate_retry_filtered()],
        scorer=hallucination_spans(),
        metadata={"track": "C", "config": "B0", "typos": typos},
    )


def us_cite_agent_solver(
    steps: int = AGENT_STEPS,
    pincite_span: bool = False,
    misspelt_names: bool = False,
    gap_names: bool = False,
    cache: CachePolicy = CACHE,
    courtlistener: bool = False,
):
    from inspect_ai.agent import AgentPrompt, AgentSubmit, react

    agent = react(
        prompt=AgentPrompt(
            instructions=TASK_PROMPT
            + "\n\n"
            + AGENT_INSTRUCTIONS.format(
                max_chars=MAX_OUTPUT_CHARS,
                steps=steps,
                span_note=PINCITE_SPAN_NOTE if pincite_span else "",
                name_rule=NAME_RULE_V3 if misspelt_names else NAME_RULE_V2,
                gap_note=GAP_NAME_NOTE if gap_names else "",
                cl_note=COURTLISTENER_NOTE if courtlistener else "",
            ),
            handoff_prompt=None,
            assistant_prompt=None,
            submit_prompt=SUBMIT_PROMPT,
        ),
        tools=[bash()],
        submit=AgentSubmit(
            description="Submit your final answer, ending with the JSON array.",
            answer_only=True,
            keep_in_messages=True,
        ),
        on_continue=CONTINUE_MESSAGE.replace("the tools", "the shell"),
    )
    return with_final_answer(agent, max_messages=2 * steps + 2, cache=cache)


@task
def us_cite_agent(
    split: str = "test",
    limit: int | None = None,
    steps: int = AGENT_STEPS,
    pincite_span: bool = False,
    misspelt_names: bool = False,
    gap_names: bool = False,
    typos: str = "labelled",
    replicate: int = 0,
    courtlistener: bool = False,
) -> Task:
    """A3: bash + cite over the CAP corpus, forced final answer after `steps` commands.
    pincite_span adds an instruction to return a wrong pincite as the citation, not the
    sentence (the dataset labels the citation). misspelt_names flags misspelt case names;
    gap_names searches by name for citations whose pages the corpus lacks. typos sets how
    misspelt case names are scored: "labelled", "optional" or "errors" (see TYPO_STANDARDS).
    replicate > 0 caches model responses under its own key, for a repeat run of the same
    configuration that samples fresh responses (replicate 0 is the first run).
    courtlistener mounts the CourtListener lookups for the citations CAP lacks, which cite
    then shows (build them first with python -m legal_agent.data.courtlistener)."""
    cache = (
        CACHE if replicate == 0 else CachePolicy(expiry=None, scopes={"replicate": str(replicate)})
    )
    return Task(
        dataset=lephantomcite(split, limit, typos),
        solver=us_cite_agent_solver(
            steps, pincite_span, misspelt_names, gap_names, cache, courtlistener
        ),
        scorer=[hallucination_spans(), bash_trace(gold_key="no_gold")],
        sandbox=("docker", str(SANDBOX_COMPOSE_CL if courtlistener else SANDBOX_COMPOSE)),
        config=GenerateConfig(cache=cache, max_tool_output=64 * 1024),
        message_limit=2 * steps + 12,
        metadata={
            "track": "C",
            "config": "A3",
            "pincite_span": pincite_span,
            "misspelt_names": misspelt_names,
            "gap_names": gap_names,
            "typos": typos,
            "replicate": replicate,
            "courtlistener": courtlistener,
        },
    )
