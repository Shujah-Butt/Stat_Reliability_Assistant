# src/verifier.py
from __future__ import annotations
import ast
import math
import numpy as np
import pandas as pd
from scipy import stats


FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "input"}
FORBIDDEN_ATTRS = {"system", "popen", "remove", "unlink", "rmdir"}


def validate_code_ast(code: str) -> tuple[bool, list[str]]:
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"Syntax error in generated code: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                issues.append(f"Disallowed function call '{node.func.id}'.")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRS:
                issues.append(f"Disallowed attribute call '{node.func.attr}'.")

    return len(issues) == 0, issues


def execute_analysis_code(code: str, df: pd.DataFrame) -> dict:
    is_safe, ast_issues = validate_code_ast(code)
    if not is_safe:
        return {
            "executed": False,
            "ast_issues": ast_issues,
            "namespace": {},
        }

    safe_globals = {
        "__builtins__": {
            "len": len,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "round": round,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "float": float,
            "int": int,
            "str": str,
            "bool": bool,
            "list": list,
            "dict": dict,
            "print": print,
        },
        "np": np,
        "pd": pd,
        "stats": stats,
    }
    local_ns: dict = {"df": df.copy(), "result": None}

    try:
        exec(code, safe_globals, local_ns)
    except Exception as exc:
        return {
            "executed": False,
            "ast_issues": [],
            "runtime_error": f"{type(exc).__name__}: {exc}",
            "namespace": local_ns,
        }

    return {
        "executed": True,
        "ast_issues": [],
        "runtime_error": None,
        "namespace": local_ns,
    }


def verify_numeric_outputs(metrics: dict) -> list[str]:
    warnings: list[str] = []
    for key, val in metrics.items():
        if isinstance(val, (int, float, np.floating, np.integer)):
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                warnings.append(f"Metric '{key}' is non-finite ({val}).")
        elif isinstance(val, (list, tuple)) and len(val) == 2:
            low, high = val
            if (
                isinstance(low, (int, float, np.floating))
                and isinstance(high, (int, float, np.floating))
                and not (math.isnan(low) or math.isnan(high))
                and low > high
            ):
                warnings.append(f"Interval '{key}' has lower bound ({low}) > upper bound ({high}).")
    return warnings