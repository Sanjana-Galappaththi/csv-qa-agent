from pathlib import Path

import pytest

from csv_qa_agent.agent import CSVAgent
from csv_qa_agent.llm import DemoClient, make_client

CSV = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


@pytest.mark.parametrize(
    "question, expected_in_code",
    [
        ("Which region has the highest revenue?", "groupby('region')['revenue'].sum()"),
        ("How many rows are there?", "len(df)"),
        ("How many orders in each region?", "value_counts"),
        ("What is the average customer rating for Electronics?", "df['category'] == 'Electronics'"),
        ("What are the column names?", "list(df.columns)"),
    ],
)
def test_demo_mode_end_to_end(question, expected_in_code):
    agent = CSVAgent(CSV, DemoClient(), verify=False)
    ans = agent.ask(question)
    assert expected_in_code in ans.code
    assert ans.attempts == 1 and ans.result_text


def test_make_client_providers():
    assert isinstance(make_client("demo"), DemoClient)
    with pytest.raises(SystemExit):
        make_client("nonsense")
