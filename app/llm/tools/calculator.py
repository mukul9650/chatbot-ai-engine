"""CalculatorTool — safe arithmetic evaluator for the agent loop.

An internal tool automatically available to every agent.
Uses Python's AST to evaluate mathematical expressions without any
arbitrary code execution risk — only numeric literals, arithmetic
operators, and a whitelist of math functions are allowed.

Supports:
  • Basic arithmetic:  + - * / // % **
  • Percentages:       10% of 500  →  50
  • Math functions:    sqrt, abs, round, ceil, floor, log, log10, sin, cos, tan, pi, e
  • Order of ops and parentheses
  • Inline discount/markup expressions (the LLM rewrites them to numeric form)
"""

import ast
import math
import operator
from typing import Any

from app.llm.tools.base import BaseTool
from app.observability.logging import get_logger

logger = get_logger(__name__)

# ── Allowed binary operators ─────────────────────────────────────────
_BINARY_OPS: dict[type, Any] = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
}

# Allowed unary operators
_UNARY_OPS: dict[type, Any] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Whitelisted math functions (name → callable)
_MATH_FUNCS: dict[str, Any] = {
    "abs":    abs,
    "round":  round,
    "sqrt":   math.sqrt,
    "ceil":   math.ceil,
    "floor":  math.floor,
    "log":    math.log,
    "log10":  math.log10,
    "log2":   math.log2,
    "sin":    math.sin,
    "cos":    math.cos,
    "tan":    math.tan,
    "asin":   math.asin,
    "acos":   math.acos,
    "atan":   math.atan,
    "exp":    math.exp,
    "pow":    math.pow,
    "min":    min,
    "max":    max,
}

# Whitelisted constants
_CONSTANTS: dict[str, float] = {
    "pi":  math.pi,
    "e":   math.e,
    "tau": math.tau,
}


class _SafeEval(ast.NodeVisitor):
    """Walk an AST and evaluate only safe numeric expressions."""

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Non-numeric constant: {node.value!r}")

    # Python < 3.8 compatibility
    def visit_Num(self, node: Any) -> Any:
        return node.n

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Operator not allowed: {type(node.op).__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return op_fn(left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unary operator not allowed: {type(node.op).__name__}")
        return op_fn(self.visit(node.operand))

    def visit_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed")
        fn = _MATH_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function not allowed: {node.func.id!r}")
        args = [self.visit(a) for a in node.args]
        return fn(*args)

    def visit_Name(self, node: ast.Name) -> Any:
        val = _CONSTANTS.get(node.id)
        if val is None:
            raise ValueError(f"Unknown name: {node.id!r}")
        return val

    def generic_visit(self, node: ast.AST) -> Any:  # type: ignore[override]
        raise ValueError(f"Node type not allowed: {type(node).__name__}")


def _safe_eval(expression: str) -> float:
    """Parse and evaluate a mathematical expression safely.

    Raises ValueError with a human-readable message on invalid input.
    """
    import re
    expr = expression.strip()
    if not expr:
        raise ValueError("Empty expression")

    # Normalise "X% of Y" → "(X/100)*Y"  MUST come before bare % substitution
    expr = re.sub(
        r"(\d+(?:\.\d+)?)\s*%\s+of\s+(\d+(?:\.\d+)?)",
        r"(\1/100)*\2",
        expr,
        flags=re.IGNORECASE,
    )

    # Normalise remaining bare percent notation: 15% → (15/100)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {exc}") from exc

    evaluator = _SafeEval()
    result = evaluator.visit(tree)

    if not isinstance(result, (int, float)):
        raise ValueError("Expression did not evaluate to a number")
    if math.isnan(result) or math.isinf(result):
        raise ValueError("Result is not a finite number")

    return float(result)


def _format_result(expression: str, result: float) -> str:
    """Return a plain-English string the LLM can use directly in its reply."""
    # Choose formatting based on magnitude and fractional part
    if result == int(result) and abs(result) < 1e12:
        formatted = f"{int(result):,}"
    elif abs(result) < 0.0001 and result != 0:
        formatted = f"{result:.6g}"
    else:
        formatted = f"{result:,.4f}".rstrip("0").rstrip(".")

    return f"Result: {formatted}"


class CalculatorTool(BaseTool):
    """Safe arithmetic tool — always available to every agent.

    The LLM should pass the expression as a standard mathematical formula.
    Percent notation (e.g. 15%) is automatically converted.
    """

    name: str = "internal_calculator"
    description: str = (
        "Evaluate a mathematical expression and return the precise numeric result. "
        "Use this for any arithmetic, percentage, discount, or financial calculation. "
        "Pass the expression as a standard formula, e.g. '999 * 12 * (1 - 15/100)'. "
        "Percent notation like '15%' is also accepted."
    )
    parameters: dict[str, Any] = {
        "expression": {
            "type": "string",
            "description": (
                "A mathematical expression to evaluate. "
                "Examples: '999 * 12', '999 * 12 * (1 - 0.15)', 'sqrt(144)', '15% of 800'."
            ),
        }
    }

    async def run(self, **kwargs: Any) -> str:
        expression: str = kwargs.get("expression", "").strip()
        if not expression:
            return "Please provide a mathematical expression to evaluate."

        try:
            result = _safe_eval(expression)
            formatted = _format_result(expression, result)
            logger.info(
                "calculator_evaluated",
                expression=expression,
                result=result,
            )
            return formatted
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            logger.warning("calculator_error", expression=expression, error=str(exc))
            return f"Could not evaluate the expression: {exc}"
