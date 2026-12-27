"""Calculator behavior and tool results supplied to the agent."""

import unittest
from unittest.mock import AsyncMock

from agent_harness.agent import ToolLoopAgent as Agent
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason
from agent_harness.tools import MathTool


class MathToolTests(unittest.TestCase):
    def test_arithmetic_and_supported_functions(self) -> None:
        cases = {
            "2 + 2": "4",
            " (2 + 3) * 4 ": "20",
            "-3 + +2": "-1",
            "7 / 2": "3.5",
            "7 // 2": "3",
            "7 % 2": "1",
            "2 ** 3 ** 2": "512",
            "sqrt(81) + abs(-2)": "11",
            "round(12345, -3)": "12000",
            "round(2.5)": "2",
            "round(3.5)": "4",
            "round(pi, 2)": "3.14",
            "round(e, 2)": "2.72",
            "1e3 / 4": "250",
            "0": "0",
        }
        tool = MathTool()
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(tool.execute(expression=expression), expected)

    def test_rejects_code_and_non_numeric_expressions(self) -> None:
        expressions = (
            "__import__('os').getcwd()",
            "(1).__class__",
            "[1, 2]",
            "'text'",
            "True",
            "x + 1",
            "1 < 2",
            "2 ^ 3",
            "sum([1, 2])",
            "sqrt(x=4)",
            "[x for x in range(10)]",
            "(-1) ** 0.5",
        )
        for expression in expressions:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                MathTool().execute(expression=expression)

    def test_rejects_invalid_input_and_excessive_calculations(self) -> None:
        expressions = (
            "",
            " ",
            None,
            "2 +",
            "1e309",
            "10 ** 101",
            "2 ** 1001",
            "1" * 1001,
            "+".join(["1"] * 40),
        )
        for expression in expressions:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                MathTool().execute(expression=expression)

    def test_division_by_zero_is_an_error(self) -> None:
        with self.assertRaises(ZeroDivisionError):
            MathTool().execute(expression="1 / 0")


class MathAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_returns_calculation_and_errors_to_model(self) -> None:
        for expression, expected in (
            ("2 + 2", Ok("4")),
            ("1 / 0", Err("ZeroDivisionError: division by zero")),
        ):
            with self.subTest(expression=expression):
                model = AsyncMock(spec=ModelClient)
                model.generate.side_effect = [
                    Ok(
                        ModelResponse(
                            StopReason.TOOL_CALL,
                            [ToolCall("math_1", "math", {"expression": expression})],
                        )
                    ),
                    Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("Done")])),
                ]
                agent = Agent("Calculate the result.", model, [MathTool()])

                result = await agent.run("Calculate the expression.")

                self.assertEqual(result.result, Ok("Done"))
                request = model.generate.await_args_list[1].args[0]
                self.assertEqual(request.messages[-1], ToolResult("math_1", expected))
                self.assertEqual(model.generate.await_count, 2)


if __name__ == "__main__":
    unittest.main()
