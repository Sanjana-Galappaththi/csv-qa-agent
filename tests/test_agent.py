from pathlib import Path

from csv_qa_agent.agent import CSVAgent, build_profile, extract_code
from csv_qa_agent.verifier import rule_checks

CSV = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


class FakeLLM:
    """Returns scripted replies in order, so no API key or network is needed."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system, messages, max_tokens=1500):
        self.calls += 1
        return self.replies.pop(0)


BAD = "```python\nresult = df['does_not_exist'].sum()\n```"
GOOD = "```python\nresult = df.groupby('region')['revenue'].sum().sort_values(ascending=False)\n```"


def test_extract_code_from_fence_and_plain():
    assert extract_code("text\n```python\nresult = 1\n```") == "result = 1"
    assert extract_code("result = 2") == "result = 2"


def test_profile_mentions_columns():
    agent = CSVAgent(CSV, FakeLLM([]))
    assert "'revenue'" in build_profile(agent.df)


def test_agent_recovers_from_error():
    llm = FakeLLM([BAD, GOOD, "The top region is shown above."])
    ans = CSVAgent(CSV, llm, verify=False).ask("Which region has the highest revenue?")
    assert ans.attempts == 2
    assert ans.answer == "The top region is shown above."
    assert "region | revenue" in ans.result_text
    assert any("KeyError" in n for n in ans.notes)


def test_reviewer_rejection_triggers_retry():
    llm = FakeLLM([
        GOOD, '{"ok": false, "reason": "should be by product"}',
        GOOD, '{"ok": true, "reason": "fine"}',
        "Final answer.",
    ])
    ans = CSVAgent(CSV, llm, verify=True).ask("q")
    assert ans.attempts == 2 and ans.verified


def test_gives_up_gracefully():
    llm = FakeLLM([BAD, BAD, BAD])
    ans = CSVAgent(CSV, llm, verify=False, max_attempts=3).ask("q")
    assert "could not" in ans.answer and ans.code == ""


def test_rule_checks():
    assert rule_checks({"type": "scalar", "value": None})
    assert rule_checks({"type": "table", "n_rows": 0, "columns": [], "rows": [], "truncated": False})
    assert not rule_checks({"type": "scalar", "value": 5})
