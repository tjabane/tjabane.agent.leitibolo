"""Try Python and Bash on a single question with an editable system prompt."""

import argparse
import asyncio
import os
from pathlib import Path
from time import monotonic

from agent_harness.agent.agent import Agent, AgentResult
from agent_harness.agent.context import Event
from agent_harness.agent.messages import Message, ToolCall, ToolResult
from agent_harness.library.result import Err, Ok
from evals.agent_factory import create_agent
from evals.config import ModelSettings
from evals.play.trace import save_trace

DEFAULT_PROMPT: Path = Path(__file__).with_name("python_prompt.txt")


async def run_question(query: str, prompt: str, settings: ModelSettings) -> int:
    """Run a question and display the recorded tool calls and answer.

    Args:
        query: User's question.
        prompt: Base system instructions.
        settings: Model configuration.

    Returns:
        Zero on success or one on agent failure.
    """
    agent: Agent
    async with create_agent(
        settings,
        instructions=prompt,
        tool_names=("run_python", "run_shell"),
        stateful_python=True,
        python_internet=True,
    ) as agent:
        start: float = monotonic()
        response: AgentResult = await agent.run(query)

    try:
        viewer: Path = save_trace(
            response, query, agent.instructions, settings.model, monotonic() - start
        )
        print(f"Trace viewer: {viewer}")
    except OSError as error:
        print(f"Could not save trace: {error}")

    event: Event
    for event in response.context.events:
        message: Message = event.message
        if isinstance(message, ToolCall):
            print(f"\n[{message.name} {message.call_id}]")
            print(
                message.arguments.get(
                    "code", message.arguments.get("command", message.arguments)
                )
            )
        elif isinstance(message, ToolResult):
            print(f"\n[Output {message.call_id}]")
            if isinstance(message.outcome, Ok):
                print(message.outcome.value)
            else:
                print(message.outcome.error)
    if isinstance(response.result, Err):
        print("\n[Agent error]", response.result.error)
        return 1
    print("\n[Answer]", response.result.value)
    return 0


def main() -> int:
    """Read the question and prompt file.

    Returns:
        The agent's exit status.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Question to ask the agent")
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=DEFAULT_PROMPT,
        help="Path to a UTF-8 system prompt file",
    )
    args: argparse.Namespace = parser.parse_args()
    try:
        prompt: str = args.system_prompt.read_text(encoding="utf-8-sig").strip()
        settings: ModelSettings = ModelSettings.from_env(
            default_model="gpt-5-mini"
            if os.getenv("MODEL_PROVIDER") == "openai"
            else "google/gemma-4-31B-it"
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not prompt:
        parser.error("The system prompt file is empty.")
    if not os.getenv("E2B_API_KEY"):
        parser.error("Set E2B_API_KEY in .env.")
    query: str = (args.question or input("Question> ")).strip()
    if not query:
        parser.error("Enter a question.")
    return asyncio.run(run_question(query, prompt, settings))


if __name__ == "__main__":
    raise SystemExit(main())
