"""Evaluate bounded arithmetic expressions without executing Python code."""

import ast
import math
import operator
from collections.abc import Callable

from agent_harness.agent.tool import Tool, ToolDefinition

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_FUNCTIONS: dict[str, Callable] = {"abs": abs, "round": round, "sqrt": math.sqrt}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_LENGTH = 1000
_MAX_NODES = 100
_MAX_MAGNITUDE = 10**100


class MathTool(Tool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="math",
            description=(
                "Calculate an arithmetic expression. Supports +, -, *, /, //, %, "
                "**, parentheses, abs(x), sqrt(x), round(x, digits), pi, and e. "
                "Use ** for powers. round uses Python's ties-to-even rounding."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _MAX_LENGTH,
                        "description": "The arithmetic expression to calculate.",
                    },
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        )

    def execute(self, *, expression: str) -> str:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("Math expression must be nonempty text.")
        if len(expression) > _MAX_LENGTH:
            raise ValueError("Math expression is too long.")
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError as error:
            raise ValueError("Invalid math expression syntax.") from error
        if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
            raise ValueError("Math expression is too complex.")
        value = _calculate(tree.body)
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)


def _calculate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.Name) and node.id in _CONSTANTS:
        value = _CONSTANTS[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _calculate(node.operand)
        value = operand if isinstance(node.op, ast.UAdd) else -operand
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _calculate(node.left), _calculate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Math exponent exceeds the limit of 1000.")
        value = _OPERATORS[type(node.op)](left, right)
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        value = _FUNCTIONS[node.func.id](*(_calculate(arg) for arg in node.args))
    else:
        raise ValueError("Unsupported math expression.")
    if type(value) not in (int, float):
        raise ValueError("Math result must be a real number.")
    if not math.isfinite(value) or abs(value) > _MAX_MAGNITUDE:
        raise ValueError("Math result exceeds the supported numeric range.")
    return value
