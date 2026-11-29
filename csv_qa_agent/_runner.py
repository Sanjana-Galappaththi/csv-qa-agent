"""Child-process entry point that executes LLM-generated pandas code.

It is launched by sandbox.run_code() as:

    python -I _runner.py <csv_path> <code_path> <max_rows>

Because of ``-I`` (isolated mode) this file must NOT import anything from the
csv_qa_agent package. The parent process only imports ``load_csv`` and
``MARKER`` from here, so heavy imports are kept inside functions.
"""
from __future__ import annotations

import builtins
import contextlib
import datetime
import io
import json
import math
import re
import statistics
import sys
import traceback

MARKER = "__CSV_QA_RESULT__"

# Only these builtins are visible to generated code (no open, exec, eval, __import__ ...).
SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "int", "isinstance",
    "iter", "len", "list", "map", "max", "min", "next", "ord", "pow", "print",
    "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "zip",
    "Exception", "ValueError", "KeyError", "TypeError", "IndexError",
    "ZeroDivisionError", "ArithmeticError", "AttributeError",
]


def load_csv(path):
    """Load any reasonably formatted CSV (handles ; and tab delimiters, odd encodings)."""
    import pandas as pd

    df = pd.read_csv(path, encoding_errors="replace")
    if df.shape[1] == 1:
        header = str(df.columns[0])
        for sep in (";", "\t", "|"):
            if sep in header:
                return pd.read_csv(path, sep=sep, encoding_errors="replace")
    return df


def _scalar(x):
    import numpy as np
    import pandas as pd

    if x is None or x is pd.NaT:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(x, str):
        return x
    return str(x)


def _clean(obj, max_rows):
    import numpy as np
    import pandas as pd

    if isinstance(obj, pd.Series):
        name = obj.name if obj.name is not None else "value"
        obj = obj.to_frame(name=name)
    if isinstance(obj, pd.DataFrame):
        total = len(obj)
        if not isinstance(obj.index, pd.RangeIndex):
            try:
                obj = obj.reset_index()
            except (ValueError, TypeError):
                pass
        head = obj.head(max_rows)
        return {
            "type": "table",
            "n_rows": total,
            "truncated": total > max_rows,
            "columns": [str(c) for c in head.columns],
            "rows": [[_scalar(v) for v in row] for row in head.itertuples(index=False, name=None)],
        }
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, dict):
        return {"type": "dict", "items": {str(k): _clean(v, max_rows) for k, v in list(obj.items())[:max_rows]}}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
        return {"type": "list", "n_items": len(items), "items": [_clean(v, max_rows) for v in items[:max_rows]]}
    return {"type": "scalar", "value": _scalar(obj)}


def main(argv):
    csv_path, code_path, max_rows = argv[1], argv[2], int(argv[3])
    out = {"ok": False, "result": None, "stdout": "", "error": None}
    buf = io.StringIO()
    try:
        import numpy as np
        import pandas as pd

        with open(code_path, encoding="utf-8") as fh:
            code = fh.read()
        df = load_csv(csv_path)
        safe = {n: getattr(builtins, n) for n in SAFE_BUILTIN_NAMES}
        env = {
            "__builtins__": safe,
            "df": df, "pd": pd, "np": np,
            "math": math, "datetime": datetime, "re": re, "statistics": statistics,
        }
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<llm_code>", "exec"), env)
        if "result" not in env:
            raise NameError("the code did not define `result`")
        out["result"] = _clean(env["result"], max_rows)
        out["ok"] = True
    except BaseException as exc:  # noqa: BLE001 - report everything back to the parent
        line = ""
        for frame in traceback.extract_tb(exc.__traceback__):
            if frame.filename == "<llm_code>":
                line = f" (line {frame.lineno})"
        out["error"] = f"{type(exc).__name__}: {exc}{line}"
    out["stdout"] = buf.getvalue()[:2000]
    sys.__stdout__.write(MARKER + json.dumps(out) + "\n")
    sys.__stdout__.flush()


if __name__ == "__main__":
    main(sys.argv)
