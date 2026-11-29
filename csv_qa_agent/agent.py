"""The agent loop: profile CSV -> LLM writes code -> safe run -> check -> retry -> explain."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ._runner import load_csv
from .llm import LLMClient
from .sandbox import ExecutionResult, render_result, run_code
from .verifier import llm_verify, rule_checks

CODE_SYSTEM = """You are a careful data analyst. You answer questions about a CSV file by writing pandas code.

Rules:
- A DataFrame called `df` is already loaded. `pd`, `np`, `math`, `datetime`, `re` and `statistics` are already imported. Do NOT write import statements.
- Never read or write files, use the network, or call eval/exec/open. Do not use df.query(); use boolean masks instead.
- Use only the columns in the dataset profile and spell them exactly as shown.
- Be explicit about data cleaning (dropping nulls, parsing dates with pd.to_datetime, converting types).
- Put the final answer in a variable called `result` (scalar, string, list, dict, Series or DataFrame). Keep it small (at most a few dozen rows).
- Reply with ONE ```python code block and nothing else."""

EXPLAIN_SYSTEM = """You turn a computed result into a short, clear answer for the user.
Use ONLY the numbers in the result. Never invent or recompute values. Mention units or filters when relevant.
If the result is empty or looks wrong, say so plainly."""


@dataclass
class AgentAnswer:
    question: str
    answer: str
    code: str = ""
    result_text: str = ""
    attempts: int = 0
    verified: bool = False
    notes: list[str] = field(default_factory=list)


def build_profile(df: pd.DataFrame, sample_rows: int = 5, max_cols: int = 60) -> str:
    """Compact description of the dataset that goes into the prompt."""
    lines = [f"Rows: {len(df)}   Columns: {df.shape[1]}", "", "Columns (name | dtype | nulls | details):"]
    for col in list(df.columns)[:max_cols]:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            detail = f"min={s.min()}, max={s.max()}, mean={round(float(s.mean()), 3)}" if s.notna().any() else "all null"
        else:
            sample = [str(v) for v in s.dropna().unique()[:5]]
            detail = f"{s.nunique()} unique, e.g. {sample}"
        lines.append(f"- {col!r} | {s.dtype} | {int(s.isna().sum())} | {detail}")
    if df.shape[1] > max_cols:
        lines.append(f"... {df.shape[1] - max_cols} more columns not shown")
    lines += ["", f"First {sample_rows} rows:", df.head(sample_rows).to_string(max_cols=max_cols)]
    return "\n".join(lines)


def extract_code(reply: str) -> str:
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, re.DOTALL)
    return (match.group(1) if match else reply).strip()


class CSVAgent:
    def __init__(
        self,
        csv_path: str | Path,
        llm: LLMClient,
        *,
        max_attempts: int = 3,
        timeout: int = 20,
        verify: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        self.llm = llm
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.verify = verify
        self.df = load_csv(self.csv_path)
        self.profile = build_profile(self.df)

    def ask(self, question: str) -> AgentAnswer:
        messages = [{"role": "user", "content": f"Dataset profile:\n{self.profile}\n\nQuestion: {question}"}]
        notes: list[str] = []
        best: tuple[str, ExecutionResult, bool] | None = None  # (code, execution, verified)

        for attempt in range(1, self.max_attempts + 1):
            reply = self.llm.complete(CODE_SYSTEM, messages)
            code = extract_code(reply)
            execution = run_code(self.csv_path, code, timeout=self.timeout)

            feedback = None
            if not execution.ok:
                feedback = f"Your code failed: {execution.error}"
                notes.append(f"attempt {attempt}: {execution.error}")
            else:
                problems = rule_checks(execution.result)
                if problems:
                    feedback = "The result looks wrong: " + " ".join(problems)
                    notes.append(f"attempt {attempt}: {' '.join(problems)}")
                elif self.verify:
                    ok, reason = llm_verify(self.llm, question, code, execution.result)
                    if not ok:
                        feedback = f"A reviewer rejected the result: {reason}"
                        notes.append(f"attempt {attempt}: reviewer said: {reason}")
                        best = (code, execution, False)  # runnable but doubted - keep as fallback
                    else:
                        best = (code, execution, True)
                else:
                    best = (code, execution, False)

            if feedback is None:
                return self._finish(question, attempt, *best, notes)

            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"{feedback}\nFix the code. Reply with one ```python block only."},
            ]

        if best is not None:  # we have a runnable result that the reviewer doubted
            notes.append("Returned the last runnable result, but the reviewer was not convinced.")
            return self._finish(question, self.max_attempts, *best, notes)
        return AgentAnswer(
            question=question,
            answer="I could not produce a reliable answer. Try rephrasing the question or check the column names.",
            attempts=self.max_attempts,
            notes=notes,
        )

    def _finish(self, question, attempts, code, execution, verified, notes) -> AgentAnswer:
        result_text = render_result(execution.result)
        prompt = f"Question: {question}\n\nComputed result:\n{result_text}"
        answer = self.llm.complete(EXPLAIN_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=500)
        return AgentAnswer(
            question=question,
            answer=answer.strip(),
            code=code,
            result_text=result_text,
            attempts=attempts,
            verified=verified,
            notes=notes,
        )
