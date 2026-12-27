"""Agent interface, ReAct base class, orchestrator, and subagent."""

from .base import Agent, AgentResult
from .orchestrator import DEFAULT_ORCHESTRATOR_INSTRUCTIONS, OrchestratorAgent
from .react import ReActAgent, compose_react_instructions
from .subagent import DEFAULT_SUBAGENT_INSTRUCTIONS, SubAgent

__all__: list[str] = [
    "Agent",
    "AgentResult",
    "DEFAULT_ORCHESTRATOR_INSTRUCTIONS",
    "DEFAULT_SUBAGENT_INSTRUCTIONS",
    "OrchestratorAgent",
    "ReActAgent",
    "SubAgent",
    "compose_react_instructions",
]
