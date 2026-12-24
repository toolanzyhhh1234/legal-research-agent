"""Bash tool for the sandboxed research agent (A1).

Inspect ships a bash() tool, but its output limit and truncation message are
generic. This one caps output at a fixed number of characters, keeps the start
of the output, and tells the model how much was cut and how to narrow the
command, so long greps cost a bounded, known amount of context.
"""

from __future__ import annotations

from inspect_ai.tool import Tool, ToolCall, ToolCallContent, ToolCallView, ToolCallViewer, tool
from inspect_ai.util import sandbox

MAX_OUTPUT_CHARS = 10_000
COMMAND_TIMEOUT = 30  # seconds

TRUNCATION_NOTE = """
[Output truncated: showing the first {shown:,} of {total:,} characters. Narrow the \
command, e.g. list matching files with rg -l, count matches with rg -c, limit lines \
with head, or print a line range with sed -n.]"""


def truncate_output(output: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the first max_chars characters, cut back to a line end, plus a note."""
    if len(output) <= max_chars:
        return output
    cut = output.rfind("\n", 0, max_chars)
    head = output[: cut if cut > max_chars // 2 else max_chars]
    return head + TRUNCATION_NOTE.format(shown=len(head), total=len(output))


def format_result(stdout: str, stderr: str, returncode: int) -> str:
    """Combine streams the way a terminal shows them, and say when nothing printed."""
    output = (stderr + ("\n" if stderr and stdout else "") + stdout) if stderr else stdout
    if not output.strip():
        return f"(no output, exit code {returncode})"
    return output


def _viewer() -> ToolCallViewer:
    def viewer(tool_call: ToolCall) -> ToolCallView:
        code = str(tool_call.arguments.get("command", "")).strip()
        return ToolCallView(
            call=ToolCallContent(title="bash", format="markdown", content=f"```bash\n{code}\n```")
        )

    return viewer


@tool(viewer=_viewer())
def bash(timeout: int = COMMAND_TIMEOUT, max_chars: int = MAX_OUTPUT_CHARS) -> Tool:
    """Run bash commands in the sandbox, with capped output."""

    async def execute(command: str) -> str:
        """Run a bash command in the research environment and return its output.

        Each call runs in a fresh shell starting in /corpus. stdout and stderr are
        returned together; long output is truncated.

        Args:
          command: The bash command to run.
        """
        result = await sandbox().exec(["bash", "-c", command], timeout=timeout, cwd="/corpus")
        return truncate_output(
            format_result(result.stdout, result.stderr, result.returncode), max_chars
        )

    return execute
