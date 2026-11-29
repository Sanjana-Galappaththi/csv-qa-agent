"""Command line interface:  python -m csv_qa_agent data.csv "your question"."""
from __future__ import annotations

import argparse

from .agent import AgentAnswer, CSVAgent
from .llm import PROVIDERS, make_client


def _print(ans: AgentAnswer, show_code: bool, show_result: bool, demo: bool = False) -> None:
    print(f"\n{ans.answer}\n")
    status = "demo mode, no AI review" if demo else ("verified" if ans.verified else "NOT verified")
    print(f"[{status} | attempts: {ans.attempts}]")
    if show_result and ans.result_text:
        print("\nRaw result:\n" + ans.result_text)
    if show_code and ans.code:
        print("\nGenerated code:\n" + ans.code)
    for note in ans.notes:
        print(f"  note: {note}")


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=True)  # the .env file wins over old system variables
    except ImportError:
        pass

    p = argparse.ArgumentParser(prog="csv_qa_agent", description="Ask questions about any CSV file.")
    p.add_argument("csv", help="path to a CSV file")
    p.add_argument("question", nargs="?", help="question to ask (omit for interactive mode)")
    p.add_argument("--provider", choices=PROVIDERS, help="anthropic (API key), ollama (free local model) or demo (offline, no AI); default: CSV_QA_PROVIDER or anthropic")
    p.add_argument("--model", help="model id for the chosen provider")
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--timeout", type=int, default=20, help="seconds allowed for the generated code")
    p.add_argument("--no-verify", action="store_true", help="skip the LLM reviewer step")
    p.add_argument("--show-code", action="store_true")
    p.add_argument("--show-result", action="store_true")
    args = p.parse_args(argv)

    llm = make_client(args.provider, args.model)
    is_demo = args.provider == "demo"
    if is_demo:
        print("DEMO MODE: rule-based answers, not a real AI. Works for simple questions such as totals/averages per group, counts, highest/lowest, missing values.")
    agent = CSVAgent(
        args.csv,
        llm,
        max_attempts=args.max_attempts,
        timeout=args.timeout,
        verify=not (args.no_verify or is_demo),
    )
    print(f"Loaded {args.csv}: {len(agent.df)} rows x {agent.df.shape[1]} columns")

    if args.question:
        _print(agent.ask(args.question), args.show_code, args.show_result, is_demo)
        return 0

    print("Interactive mode. Type a question, or 'exit' to quit.")
    while True:
        try:
            q = input("\n? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in {"exit", "quit", "q"}:
            return 0
        if q:
            _print(agent.ask(q), args.show_code, args.show_result, is_demo)
