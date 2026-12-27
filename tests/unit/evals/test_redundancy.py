"""Offline regression checks for repeated tool calls."""

import unittest

from evals.redundancy import Record, annotate, measure


def pair(name: str, source: str, output: str | None) -> list[Record]:
    """Build a serialized call and result.

    Args:
        name: Tool name.
        source: Code, command or expression.
        output: Successful output or None for a tool failure.

    Returns:
        A pair of trace events.
    """
    field: str = {"math": "expression", "run_shell": "command"}.get(name, "code")
    return [
        {
            "message": {
                "type": "tool_call",
                "name": name,
                "call_id": "id",
                "arguments": {field: source},
            }
        },
        {
            "message": {
                "type": "tool_result",
                "call_id": "id",
                "outcome": {"value": output}
                if output is not None
                else {"error": "timeout"},
            }
        },
    ]


class RedundancyTests(unittest.TestCase):
    def test_marathon_and_distinct_calculation(self) -> None:
        events: list[Record] = (
            pair("math", "(a / (b / c)) / d", "17")
            + pair("math", "a/(b/c)/d", "17")
            + pair("math", "16+1", "17")
        )
        self.assertEqual(
            measure(events),
            {
                "total": 3,
                "redundant": 1,
                "rate": 1 / 3,
                "flags": [{"tool": "math", "event": 3, "repeats": 1}],
            },
        )

    def test_retries_and_changed_observations(self) -> None:
        events: list[Record] = (
            pair("run_python", "x", None) * 2
            + pair("run_python", "x", "NameError: x") * 2
            + pair("run_shell", "cat x", "Exit code: 1\nstderr: missing") * 2
            + pair("run_python", "x", "1")
            + pair("run_python", "x", "2")
        )
        self.assertEqual(
            measure(events), {"total": 8, "redundant": 0, "rate": 0, "flags": []}
        )

    def test_scope_and_coverage(self) -> None:
        report: Record = {"results": [{}, {}, {}, {}]}
        once: list[Record] = pair("run_python", "print(1)", "1")
        annotate(
            report,
            {
                "traces": [
                    {"events": once},
                    {"events": once + pair("run_python", "print( 1 )", "1")},
                    {"events": None},
                    {"events": []},
                ]
            },
        )
        self.assertIsNone(report["results"][2]["tool_redundancy"])
        self.assertIsNone(report["results"][3]["tool_redundancy"]["rate"])
        self.assertEqual(
            report["tool_redundancy"],
            {
                "measured_tasks": 3,
                "total": 3,
                "redundant": 1,
                "rate": 1 / 3,
            },
        )
