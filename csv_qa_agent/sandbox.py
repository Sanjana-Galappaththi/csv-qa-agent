"""Safe execution of LLM-generated pandas code.

Two layers of defence (defence in depth, NOT a perfect jail):

1. Static check  - the code is parsed with ``ast`` and rejected if it imports
   modules, touches dunder attributes, calls file/network/eval functions, etc.
2. Isolated run  - the code runs in a separate Python process (``python -I``)
   with a timeout, CPU/memory limits (on Linux/macOS), a stripped environment
   (no API keys) and a whitelist of builtins.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from ._runner import MARKER

RUNNER = Path(__file__).with_name("_runner.py")

FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "exit", "quit",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "memoryview",
    "help", "license", "copyright", "credits", "os", "sys", "subprocess", "socket",
    "importlib", "pathlib", "shutil", "pickle", "builtins", "ctypes",
}

FORBIDDEN_ATTRS = {
    # pandas / numpy file and code-execution entry points
    "eval", "query", "to_csv", "to_excel", "to_pickle", "to_parquet", "to_feather",
    "to_hdf", "to_sql", "to_stata", "to_clipboard", "to_xml", "to_orc", "to_gbq",
    "load", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
    "memmap", "fromregex", "ctypeslib", "f2py", "testing",
    # modules / process access reachable through objects
    "io", "os", "sys", "subprocess", "system", "popen", "spawn", "fork", "environ",
    "getenv", "remove", "unlink", "rmdir", "mkdir", "open", "compat", "util",
}


class UnsafeCodeError(Exception):
    """Raised when generated code fails the static safety check."""


def validate_code(code: str) -> None:
    """Raise UnsafeCodeError if ``code`` is not allowed to run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCodeError(f"SyntaxError: {exc.msg} (line {exc.lineno})") from exc

    assigns_result = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError(
                "Import statements are not allowed. pd, np, math, datetime, re and statistics are already available."
            )
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                raise UnsafeCodeError(f"Use of '{node.id}' is not allowed.")
            if node.id == "result" and isinstance(node.ctx, ast.Store):
                assigns_result = True
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") or attr in FORBIDDEN_ATTRS or attr.startswith("read_"):
                raise UnsafeCodeError(f"Access to attribute '.{attr}' is not allowed.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise UnsafeCodeError("Strings containing '__' are not allowed.")
        elif isinstance(node, (ast.ClassDef, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise UnsafeCodeError(f"{type(node).__name__} is not allowed.")
    if not assigns_result:
        raise UnsafeCodeError("The code must assign the final answer to a variable named `result`.")


@dataclass
class ExecutionResult:
    ok: bool
    result: dict | None = None
    stdout: str = ""
    error: str | None = None
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def _limit_resources(cpu_seconds: int, memory_mb: int):
    """Build a preexec_fn applying resource limits (POSIX only)."""
    if os.name != "posix":
        return None

    def apply() -> None:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
            limit = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, ValueError, OSError):
            pass  # best effort: some platforms (macOS) refuse RLIMIT_AS

    return apply


def _clean_env() -> dict[str, str]:
    """Environment for the child: no API keys or other secrets."""
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_code(
    csv_path: str | Path,
    code: str,
    *,
    timeout: int = 20,
    max_rows: int = 50,
    memory_mb: int = 2048,
) -> ExecutionResult:
    """Validate then execute ``code`` against the CSV in an isolated subprocess."""
    start = time.time()
    try:
        validate_code(code)
    except UnsafeCodeError as exc:
        return ExecutionResult(ok=False, error=f"Rejected by safety check: {exc}", seconds=time.time() - start)

    with tempfile.TemporaryDirectory(prefix="csvqa_") as tmp:
        code_file = Path(tmp) / "snippet.py"
        code_file.write_text(code, encoding="utf-8")
        cmd = [sys.executable, "-I", str(RUNNER), str(Path(csv_path).resolve()), str(code_file), str(max_rows)]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=tmp,
                env=_clean_env(),
                preexec_fn=_limit_resources(timeout, memory_mb),
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(ok=False, error=f"Timed out after {timeout}s (code too slow or infinite loop).",
                                   seconds=time.time() - start)

    payload = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(MARKER):
            payload = json.loads(line[len(MARKER):])
            break
    elapsed = time.time() - start
    if payload is None:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        return ExecutionResult(
            ok=False,
            error="Process ended without a result (probably hit the memory/CPU limit). " + " ".join(tail),
            seconds=elapsed,
        )
    return ExecutionResult(
        ok=payload["ok"], result=payload["result"], stdout=payload["stdout"],
        error=payload["error"], seconds=elapsed,
    )


def render_result(result: dict | None, indent: int = 0) -> str:
    """Turn the JSON result into compact text for prompts and the CLI."""
    pad = " " * indent
    if result is None:
        return f"{pad}None"
    kind = result["type"]
    if kind == "scalar":
        return f"{pad}{result['value']!r}"
    if kind == "table":
        cols = result["columns"]
        lines = [pad + " | ".join(cols), pad + "-+-".join("-" * max(3, len(c)) for c in cols)]
        for row in result["rows"]:
            lines.append(pad + " | ".join("" if v is None else str(v) for v in row))
        if result["truncated"]:
            lines.append(f"{pad}... ({result['n_rows']} rows in total, first {len(result['rows'])} shown)")
        return "\n".join(lines)
    if kind == "dict":
        return "\n".join(f"{pad}{k}: {render_result(v).strip()}" for k, v in result["items"].items())
    if kind == "list":
        return "\n".join(f"{pad}- {render_result(v).strip()}" for v in result["items"]) or f"{pad}[]"
    return f"{pad}{result}"
