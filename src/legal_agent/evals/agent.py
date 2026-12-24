"""Agent configurations and trajectory metrics, shared across tracks."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable

from inspect_ai.agent import Agent, AgentPrompt, AgentState, AgentSubmit, react, run
from inspect_ai.model import (
    CachePolicy,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    get_model,
)
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import mcp_server_stdio, mcp_tools
from inspect_ai.util import message_limit

from legal_agent.tools.shell import MAX_OUTPUT_CHARS, TRUNCATION_NOTE, bash

# Every prompt the agent sees is set here explicitly; none of react()'s
# defaults are used, so prompt ablations measure our text only.
RESEARCH_INSTRUCTIONS = """\
You have research tools over {corpus_description}. Use them to research the question \
before answering:

- Search with several different phrasings. Passages often use different wording from \
the question, so include the legal terms and concepts a bench book would use.
- Read the most promising passages in full before relying on them. Check neighbouring \
passages when a topic continues.
- Base your answer on what the passages say, and cite the passage IDs you rely on in \
square brackets, e.g. [1.2-c2-s2].
- If the passages do not settle the question, say so and give your best answer, making \
clear which parts are not supported by the passages."""

SUBMIT_PROMPT = """\
When you have finished researching, call the submit() tool with your complete final \
answer. Only the text passed to submit() is returned to the user."""

CONTINUE_MESSAGE = """\
Continue researching with the tools, or call submit() with your final answer if you \
have finished."""


def research_server(corpus: str):
    """The Legal Research Agent MCP server for a corpus, run as a stdio subprocess."""
    return mcp_server_stdio(
        name="legal-research-agent",
        command=sys.executable,
        args=["-m", "legal_agent.tools.server", "--corpus", corpus],
    )


def research_agent(system_prompt: str, corpus: str, corpus_description: str) -> Agent:
    """A2: ReAct agent with the MCP search and read tools."""
    return react(
        prompt=AgentPrompt(
            instructions=system_prompt
            + "\n\n"
            + RESEARCH_INSTRUCTIONS.format(corpus_description=corpus_description),
            handoff_prompt=None,
            assistant_prompt=None,
            submit_prompt=SUBMIT_PROMPT,
        ),
        tools=[mcp_tools(research_server(corpus))],
        submit=AgentSubmit(
            description="Submit your final answer to the user.",
            answer_only=True,
            # Keep the call in the history so trajectories show whether the agent
            # submitted or ran out of budget (safe: no handoff agents here).
            keep_in_messages=True,
        ),
        on_continue=CONTINUE_MESSAGE,
    )


BASH_RESEARCH_INSTRUCTIONS = """\
You have a bash shell in a sandbox containing {corpus_description}. The passages are \
Markdown files under /corpus (read-only), one file per passage, at \
/corpus/<part>/<section>/<passage-id>.md. Each file starts with a heading giving the \
passage ID and title, e.g. "# [1.2-c2-s2] 1.2 Excusing Jurors". /corpus/TOC.md lists \
every passage's file and title. rg (ripgrep), grep, find, sed, awk, head and wc are \
available; there is no network. Use the shell to research the question before answering:

- Search with several different phrasings. Passages often use different wording from \
the question, so include the legal terms and concepts a bench book would use. \
Case-insensitive searches (rg -i), listing matching files (rg -l) and counting matches \
(rg -c) help you survey the corpus before reading.
- Read the most promising passages in full (cat) before relying on them. Other files \
in the same section folder often continue the topic.
- Command output is capped at about {max_chars:,} characters, so narrow broad searches.
- Base your answer on what the passages say, and cite the passage IDs you rely on in \
square brackets, e.g. [1.2-c2-s2].
- If the passages do not settle the question, say so and give your best answer, making \
clear which parts are not supported by the passages."""


SEARCH_COMMAND_NOTE = """\
There is also a search command for ranked keyword (BM25) search over the passages: \
search [-k N] words... prints the best-matching files with their titles and an excerpt \
(10 results by default, at most 20). Use it to find passages on a topic when you do not \
know their exact wording, and rg for exact phrases, case names and section numbers."""

_BASH_RESEARCH_START = " Use the shell to research the question before answering:"


def bash_instructions(corpus_description: str, search_command: bool = False) -> str:
    """Research instructions for the Bash agents; A3 adds the search command note."""
    text = BASH_RESEARCH_INSTRUCTIONS.format(
        corpus_description=corpus_description, max_chars=MAX_OUTPUT_CHARS
    )
    if search_command:
        assert _BASH_RESEARCH_START in text
        text = text.replace(
            _BASH_RESEARCH_START, "\n\n" + SEARCH_COMMAND_NOTE + "\n\n" + _BASH_RESEARCH_START[1:]
        )
    return text


def bash_research_agent(
    system_prompt: str, corpus_description: str, search_command: bool = False
) -> Agent:
    """A1: ReAct agent with one bash tool over the corpus as files in a sandbox.
    A3 (search_command=True): the sandbox also has a BM25 `search` command.
    """
    return react(
        prompt=AgentPrompt(
            instructions=system_prompt
            + "\n\n"
            + bash_instructions(corpus_description, search_command),
            handoff_prompt=None,
            assistant_prompt=None,
            submit_prompt=SUBMIT_PROMPT,
        ),
        tools=[bash()],
        submit=AgentSubmit(
            description="Submit your final answer to the user.",
            answer_only=True,
            keep_in_messages=True,
        ),
        on_continue=CONTINUE_MESSAGE.replace("the tools", "the shell"),
    )


FINAL_ANSWER_PROMPT = """\
You have used your research budget and can no longer use the tools. Based on the \
research so far, give your final answer now: a direct answer first, then the legal \
basis, citing the passage IDs you rely on. If the research did not settle the question, \
say so and give your best answer."""


def drop_unanswered_tool_calls(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Remove tool calls that have no result (e.g. the agent was stopped mid-turn).

    Model APIs reject a history in which a tool call has no matching result.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)}
    cleaned: list[ChatMessage] = []
    for m in messages:
        if isinstance(m, ChatMessageAssistant) and m.tool_calls:
            kept = [tc for tc in m.tool_calls if tc.id in answered]
            if len(kept) != len(m.tool_calls):
                if not kept and not m.text.strip():
                    continue
                m = m.model_copy(update={"tool_calls": kept or None})
        cleaned.append(m)
    return cleaned


@solver
def with_final_answer(agent: Agent, max_messages: int, cache: CachePolicy | bool = False) -> Solver:
    """Run an agent under a message budget; if the budget runs out before it
    submits, ask once more, with no tools, for a final answer.

    Sets state.metadata["forced_final_answer"] when the extra call was made.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        agent_state, limit_error = await run(
            agent, AgentState(messages=state.messages), limits=[message_limit(max_messages)]
        )
        state.messages = agent_state.messages
        state.output = agent_state.output
        state.metadata["forced_final_answer"] = False
        if limit_error is not None:
            messages = drop_unanswered_tool_calls(state.messages)
            messages.append(ChatMessageUser(content=FINAL_ANSWER_PROMPT))
            output = await get_model().generate(input=messages, tools=[], cache=cache)
            state.messages = [*messages, output.message]
            state.output = output
            state.metadata["forced_final_answer"] = True
        return state

    return solve


def _tool_name(m: ChatMessageTool) -> str:
    return (m.function or "").split("/")[-1].split(".")[-1]


@scorer(metrics={"*": [mean()]})
def agent_trace() -> Scorer:
    """Trajectory metrics: tool use, errors, and whether the gold passage was seen.

    gold_in_search: the gold passage ID appeared in any search result.
    gold_read: the gold passage was opened with read.
    """

    async def score(state: TaskState, target: Target) -> Score:
        gold = state.metadata.get("relevant_passage_id")
        tool_msgs = [m for m in state.messages if isinstance(m, ChatMessageTool)]
        calls = [
            tc
            for m in state.messages
            if isinstance(m, ChatMessageAssistant)
            for tc in (m.tool_calls or [])
        ]
        searches = [m for m in tool_msgs if _tool_name(m) == "search"]
        reads = [m for m in tool_msgs if _tool_name(m) == "read"]
        submits = [tc for tc in calls if tc.function == "submit"]
        value = {
            "tool_calls": float(len(calls) - len(submits)),
            "searches": float(len(searches)),
            "reads": float(len(reads)),
            "tool_errors": float(sum(1 for m in tool_msgs if m.error is not None)),
            "turns": float(sum(1 for m in state.messages if isinstance(m, ChatMessageAssistant))),
            "submitted": float(bool(submits)),
            "forced_final_answer": float(bool(state.metadata.get("forced_final_answer"))),
        }
        if gold:
            value["gold_in_search"] = float(any(f"[{gold}]" in m.text for m in searches))
            value["gold_read"] = float(
                any(m.error is None and m.text.startswith(f"[{gold}]") for m in reads)
            )
        return Score(value=value)

    return score


def mentions_id(text: str, passage_id: str) -> bool:
    """Whether text mentions a passage ID as a whole ID (1.2-c2-s2 does not match
    1.2-c2-s20 or 11.2-c2-s2), e.g. in a file path or a [bracketed] citation."""
    return re.search(rf"(?<![\w.]){re.escape(passage_id)}(?!\w)", text) is not None


def content_lines(text: str, min_chars: int = 20) -> list[str]:
    """The substantive lines of a passage, used to detect that it was printed."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= min_chars]
    return lines or [text.strip()]


@scorer(metrics={"*": [mean()]})
def bash_trace(
    passage_text: Callable[[str], str] | None = None,
    gold_key: str = "relevant_passage_id",
    gold_text_key: str | None = None,
) -> Scorer:
    """Trajectory metrics for the Bash agent.

    The gold passage is state.metadata[gold_key] (an ID or file path); its text
    comes from passage_text(gold) or, if gold_text_key is set, from metadata.

    gold_seen: the gold passage ID appeared in any command output (e.g. as a
      file path in a search result).
    gold_read: at least half of the gold passage's substantive lines appeared in
      command output, whether by cat, sed or search context.
    truncated: commands whose output hit the cap.
    """

    async def score(state: TaskState, target: Target) -> Score:
        gold = state.metadata.get(gold_key)
        tool_msgs = [m for m in state.messages if isinstance(m, ChatMessageTool)]
        bash_msgs = [m for m in tool_msgs if _tool_name(m) == "bash"]
        calls = [
            tc
            for m in state.messages
            if isinstance(m, ChatMessageAssistant)
            for tc in (m.tool_calls or [])
        ]
        submits = [tc for tc in calls if tc.function == "submit"]
        marker = TRUNCATION_NOTE.strip().split(":")[0]
        value = {
            "tool_calls": float(len(calls) - len(submits)),
            "tool_errors": float(sum(1 for m in tool_msgs if m.error is not None)),
            "truncated": float(sum(1 for m in bash_msgs if marker in m.text)),
            "output_chars": float(sum(len(m.text) for m in bash_msgs)),
            "turns": float(sum(1 for m in state.messages if isinstance(m, ChatMessageAssistant))),
            "submitted": float(bool(submits)),
            "forced_final_answer": float(bool(state.metadata.get("forced_final_answer"))),
        }
        if gold:
            outputs = "\n".join(m.text for m in bash_msgs)
            text = state.metadata[gold_text_key] if gold_text_key else passage_text(gold)
            lines = content_lines(text)
            seen = sum(1 for ln in lines if ln in outputs)
            value["gold_seen"] = float(mentions_id(outputs, gold))
            value["gold_read"] = float(seen / len(lines) >= 0.5)
        return Score(value=value)

    return score
