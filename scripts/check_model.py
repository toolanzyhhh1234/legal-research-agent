"""Check the Meta Model API before building on it.

Answers four questions:
  1. Which Muse model IDs does the API list?
  2. Does a plain Chat Completions request work, and what usage fields come back?
  3. Does tool calling work on Chat Completions, and is reasoning returned?
  4. Does tool calling work on the Responses API, and are reasoning items
     returned so they can be replayed between tool calls?

Raw responses are written to logs/model_check/ for inspection.

Usage:
    .venv/bin/python scripts/check_model.py [--model MODEL_ID]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

BASE_URL = "https://api.meta.ai/v1"
LOG_DIR = Path("logs/model_check")

TOOL_SCHEMA = {
    "name": "get_section",
    "description": "Return the text of a section of an Australian Act.",
    "parameters": {
        "type": "object",
        "properties": {
            "act": {"type": "string", "description": "Short title of the Act"},
            "section": {"type": "string", "description": "Section number, e.g. 5B"},
        },
        "required": ["act", "section"],
    },
}

FAKE_SECTION_TEXT = (
    "5B General principles\n"
    "(1) A person is not negligent in failing to take precautions against a risk "
    "of harm unless—\n"
    "(a) the risk was foreseeable (that is, it is a risk of which the person knew "
    "or ought to have known), and\n"
    "(b) the risk was not insignificant, and\n"
    "(c) in the circumstances, a reasonable person in the person's position would "
    "have taken those precautions."
)

QUESTION = (
    "Use the get_section tool to read section 5B of the Civil Liability Act 2002 "
    "(NSW), then list the three conditions it sets out, in one sentence each."
)


def dump(name: str, obj) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    data = obj.model_dump() if hasattr(obj, "model_dump") else obj
    (LOG_DIR / f"{name}.json").write_text(json.dumps(data, indent=2, default=str))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def list_models(client: OpenAI) -> list[str]:
    section("1. Models")
    models = client.models.list()
    dump("models", models)
    ids = sorted(m.id for m in models.data)
    muse = [i for i in ids if "muse" in i.lower()]
    print(f"{len(ids)} models listed; Muse models: {muse or 'none'}")
    return ids


def chat_plain(client: OpenAI, model: str) -> None:
    section("2. Chat Completions, plain")
    r = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "In one sentence: what is the High Court of Australia?"}
        ],
    )
    dump("chat_plain", r)
    msg = r.choices[0].message
    print("answer:", (msg.content or "").strip()[:200])
    print("usage:", r.usage.model_dump() if r.usage else None)


def chat_tools(client: OpenAI, model: str) -> None:
    section("3. Chat Completions, tool loop")
    tools = [{"type": "function", "function": TOOL_SCHEMA}]
    messages: list[dict] = [{"role": "user", "content": QUESTION}]
    r1 = client.chat.completions.create(model=model, messages=messages, tools=tools)
    dump("chat_tools_turn1", r1)
    msg = r1.choices[0].message
    calls = msg.tool_calls or []
    extra = sorted(set((msg.model_extra or {}).keys()))
    print(f"turn 1: {len(calls)} tool call(s); extra message fields: {extra or 'none'}")
    if not calls:
        print("FAIL: no tool call on Chat Completions")
        return
    for c in calls:
        print(f"  call: {c.function.name}({c.function.arguments})")
    messages.append(msg.model_dump(exclude_none=True))
    for c in calls:
        messages.append({"role": "tool", "tool_call_id": c.id, "content": FAKE_SECTION_TEXT})
    r2 = client.chat.completions.create(model=model, messages=messages, tools=tools)
    dump("chat_tools_turn2", r2)
    print("turn 2 answer:", (r2.choices[0].message.content or "").strip()[:300])
    print("turn 2 usage:", r2.usage.model_dump() if r2.usage else None)


def responses_tools(client: OpenAI, model: str) -> None:
    section("4. Responses API, tool loop")
    tools = [{"type": "function", **TOOL_SCHEMA}]
    try:
        r1 = client.responses.create(
            model=model,
            input=[{"role": "user", "content": QUESTION}],
            tools=tools,
            store=False,
            include=["reasoning.encrypted_content"],
        )
    except Exception as e:  # report and continue: the endpoint may not exist
        print(f"FAIL: Responses API request failed: {type(e).__name__}: {e}")
        return
    dump("responses_turn1", r1)
    types = [item.type for item in r1.output]
    print("turn 1 output item types:", types)
    reasoning = [i for i in r1.output if i.type == "reasoning"]
    if reasoning:
        enc = getattr(reasoning[0], "encrypted_content", None)
        print(f"reasoning items: {len(reasoning)}; encrypted_content present: {bool(enc)}")
    calls = [i for i in r1.output if i.type == "function_call"]
    if not calls:
        print("FAIL: no function_call on Responses API")
        return
    # Replay every output item (including reasoning) plus the tool results.
    next_input: list = [{"role": "user", "content": QUESTION}]
    next_input += [i.model_dump(exclude_none=True) for i in r1.output]
    for c in calls:
        print(f"  call: {c.name}({c.arguments})")
        next_input.append(
            {"type": "function_call_output", "call_id": c.call_id, "output": FAKE_SECTION_TEXT}
        )
    try:
        r2 = client.responses.create(
            model=model,
            input=next_input,
            tools=tools,
            store=False,
            include=["reasoning.encrypted_content"],
        )
    except Exception as e:
        print(f"FAIL: replaying reasoning items was rejected: {type(e).__name__}: {e}")
        return
    dump("responses_turn2", r2)
    print("turn 2 answer:", (r2.output_text or "").strip()[:300])
    print("turn 2 usage:", r2.usage.model_dump() if r2.usage else None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="muse-ember-1.1")
    args = parser.parse_args()

    load_dotenv()
    key = os.environ.get("META_AI_API_KEY")
    if not key:
        print("META_AI_API_KEY is not set (expected in .env)", file=sys.stderr)
        return 1
    client = OpenAI(
        api_key=key, base_url=os.environ.get("META_AI_BASE_URL") or BASE_URL, timeout=120
    )

    ids = list_models(client)
    if args.model not in ids:
        print(f"WARNING: {args.model!r} is not in the model list")

    for step in (chat_plain, chat_tools, responses_tools):
        try:
            step(client, args.model)
        except Exception as e:
            print(f"FAIL: {type(e).__name__}: {e}")
    print(f"\nRaw responses written to {LOG_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
