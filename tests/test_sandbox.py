from pathlib import Path

import pytest

from csv_qa_agent.sandbox import UnsafeCodeError, render_result, run_code, validate_code

CSV = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


@pytest.mark.parametrize(
    "code",
    [
        "import os\nresult = 1",
        "result = open('x.txt').read()",
        "result = df.__class__",
        "result = pd.read_csv('other.csv')",
        "df.to_csv('leak.csv')\nresult = 1",
        "result = eval('1+1')",
        "result = getattr(df, 'shape')",
        "result = df.query('revenue > 5')",
        "result = np.load('x.npy')",
        "x = 1",  # no `result`
        "result = (",  # syntax error
    ],
)
def test_unsafe_code_is_rejected(code):
    with pytest.raises(UnsafeCodeError):
        validate_code(code)


def test_safe_code_is_accepted():
    validate_code("result = df.groupby('region')['revenue'].sum()")


def test_runs_groupby_and_returns_table():
    res = run_code(CSV, "result = df.groupby('region')['revenue'].sum().sort_values(ascending=False)")
    assert res.ok, res.error
    assert res.result["type"] == "table"
    assert res.result["columns"] == ["region", "revenue"]
    assert "region" in render_result(res.result)


def test_scalar_result():
    res = run_code(CSV, "result = int(len(df))")
    assert res.ok and res.result == {"type": "scalar", "value": 120}


def test_runtime_error_is_reported_with_line():
    res = run_code(CSV, "x = 1\nresult = df['nope'].sum()")
    assert not res.ok
    assert "KeyError" in res.error and "line 2" in res.error


def test_infinite_loop_times_out():
    res = run_code(CSV, "while True:\n    pass\nresult = 1", timeout=2)
    assert not res.ok and "Timed out" in res.error


def test_unsafe_code_is_not_executed():
    res = run_code(CSV, "import os\nresult = 1")
    assert not res.ok and "Rejected" in res.error
