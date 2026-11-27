"""Safe AST-based arithmetic calculator.

Strictly evaluates mathematical expressions using Python's AST.
NEVER uses eval(), exec(), or exposes built-ins.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

from forgeai.tools.base import Tool, ToolResult

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float | int], float | int]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_BIN_OPS: dict[type[ast.operator], Callable[[float | int, float | int], float | int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_MAX_EXPR_LEN = 200
_MAX_POWER = 1000


def _safe_eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")

    if isinstance(node, ast.UnaryOp):
        uop_type = type(node.op)
        if uop_type not in _UNARY_OPS:
            raise ValueError(f"Unary operator not allowed: {uop_type}")
        operand = _safe_eval_node(node.operand)
        return _UNARY_OPS[uop_type](operand)

    if isinstance(node, ast.BinOp):
        bop_type = type(node.op)
        if bop_type not in _BIN_OPS:
            raise ValueError(f"Binary operator not allowed: {bop_type}")
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)

        if bop_type is ast.Pow and isinstance(right, (int, float)) and abs(right) > _MAX_POWER:
            raise ValueError("Exponent too large")

        if bop_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("Division by zero")

        return _BIN_OPS[bop_type](left, right)

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


class CalculatorTool(Tool):
    name = "calculator"
    description = "Perform safe, deterministic mathematical and arithmetic calculations."
    when_not_to_use = (
        "Do NOT use for textual analysis, dates, entity lookups, or non-arithmetic questions."
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression (e.g. '120 * 4 + 35.5')",
            }
        },
        "required": ["expression"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        expr = kwargs.get("expression", "")
        if not isinstance(expr, str) or not expr.strip():
            return ToolResult(success=False, output=None, error="Empty expression")

        expr = expr.strip()
        if len(expr) > _MAX_EXPR_LEN:
            return ToolResult(success=False, output=None, error="Expression exceeds length limit")

        try:
            tree = ast.parse(expr, mode="eval")
            res = _safe_eval_node(tree)
            return ToolResult(success=True, output=res)
        except Exception as exc:
            return ToolResult(success=False, output=None, error=f"Calculation error: {exc}")
