"""Agent interfaces, execution loops, and concrete agent architectures."""

from .base import Agent, AgentResult
from .delegator import DEFAULT_DELEGATOR_INSTRUCTIONS, DelegatorAgent
from .loop import ToolLoopAgent
from .worker import DEFAULT_WORKER_INSTRUCTIONS, CodeWorkerAgent

__all__: list[str] = [
    "Agent",
    "AgentResult",
    "CodeWorkerAgent",
    "DEFAULT_DELEGATOR_INSTRUCTIONS",
    "DEFAULT_WORKER_INSTRUCTIONS",
    "DelegatorAgent",
    "ToolLoopAgent",
]
