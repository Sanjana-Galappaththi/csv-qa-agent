"""Checks that an executed result is plausible and actually answers the question."""
from __future__ import annotations

import json
import re

from .llm import LLMClient
from .sandbox import render_result

VERIFY_SYSTEM = """You are a strict reviewer of data-analysis answers.
You get a question about a CSV file, the pandas code that was run, and its output.
Decide whether the output correctly and completely answers the question.
Check: right columns used, right filter/aggregation, sensible units, nothing obviously dropped.
Reply with JSON only: {"ok": true or false, "reason": "one short sentence"}"""


def rule_checks(result: dict | None) -> list[str]:
    """Cheap deterministic checks. Returns a list of problems (empty = fine)."""
    if result is None:
        return ["`result` is None."]
    kind = result["type"]
    if kind == "scalar":
        value = result["value"]
        if value is None:
            return ["`result` is NaN/None - maybe a wrong column, a bad filter or missing values."]
        if isinstance(value, str) and not value.strip():
            return ["`result` is an empty string."]
    elif kind == "table":
        if result["n_rows"] == 0:
            return ["`result` is an empty table - the filter probably matched nothing (check spelling/case)."]
        if all(v is None for row in result["rows"] for v in row):
            return ["Every value in `result` is NaN."]
    elif kind in ("list", "dict") and not (result.get("items")):
        return ["`result` is empty."]
    return []


def llm_verify(llm: LLMClient, question: str, code: str, result: dict) -> tuple[bool, str]:
    """Ask the model to review the result. Fails open (ok=True) if the reply can't be parsed."""
    prompt = f"Question: {question}\n\nCode:\n{code}\n\nOutput:\n{render_result(result)}"
    reply = llm.complete(VERIFY_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=200)
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return True, "reviewer reply could not be parsed"
    try:
        data = json.loads(match.group(0))
        return bool(data.get("ok", True)), str(data.get("reason", ""))
    except json.JSONDecodeError:
        return True, "reviewer reply could not be parsed"
