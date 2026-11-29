"""LLM backends. The agent only needs an object with a ``complete()`` method.

Providers:
  anthropic - Claude through the Anthropic API (needs an API key with credit)
  ollama    - a free local model running on your own computer (https://ollama.com), no key
  demo      - an offline rule-based stand-in, NOT an AI; for demos and testing without any key
"""
from __future__ import annotations

import ast
import json
import os
import re
import urllib.error
import urllib.request
from typing import Protocol

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
PROVIDERS = ("anthropic", "ollama", "demo")


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict], max_tokens: int = 1500) -> str: ...


class AnthropicClient:
    """Claude via the official Anthropic SDK. Reads ANTHROPIC_API_KEY (from .env or the environment)."""

    def __init__(self, model: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc
        key = (os.getenv("ANTHROPIC_API_KEY") or "").strip().strip('"').strip("'")
        if not key or key == "your-api-key-here":
            raise SystemExit(
                "No real ANTHROPIC_API_KEY found in .env.\n"
                "No API key? Run with --provider demo (offline) or --provider ollama (free local model)."
            )
        # Leftover variables from other tools can override the key and cause "Invalid bearer token".
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=key, base_url=os.getenv("CSV_QA_BASE_URL", DEFAULT_BASE_URL))
        self.model = model or os.getenv("CSV_QA_MODEL", DEFAULT_MODEL)

    def complete(self, system: str, messages: list[dict], max_tokens: int = 1500) -> str:
        try:
            response = self.client.messages.create(
                model=self.model, max_tokens=max_tokens, system=system, messages=messages
            )
        except self._anthropic.AuthenticationError:
            raise SystemExit(
                "Authentication failed (401): the API key was rejected.\n"
                "Create a key at console.anthropic.com > API Keys, or run with --provider demo / --provider ollama."
            ) from None
        return "".join(block.text for block in response.content if block.type == "text")


class OllamaClient:
    """A free local model served by Ollama (https://ollama.com). No API key, no internet needed after download."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.host = (host if host.startswith("http") else f"http://{host}").rstrip("/")

    def complete(self, system: str, messages: list[dict], max_tokens: int = 1500) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}] + messages,
            "options": {"num_predict": max_tokens},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.load(resp)["message"]["content"]
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise SystemExit(f"Model '{self.model}' is not downloaded. Run:  ollama pull {self.model}") from None
            raise SystemExit(f"Ollama error {exc.code}: {exc.reason}") from None
        except urllib.error.URLError:
            raise SystemExit(
                f"Cannot reach Ollama at {self.host}. Install it from ollama.com, start it, "
                f"then run:  ollama pull {self.model}"
            ) from None


class DemoClient:
    """Offline, rule-based stand-in for an LLM. It is NOT an AI.

    It recognises a few common question types (row counts, totals/averages by group,
    highest/lowest, counts per category, missing values, column lists) and writes
    matching pandas code, so the whole pipeline (safety check, sandbox, result check,
    answer) can run without any API key.
    """

    def complete(self, system: str, messages: list[dict], max_tokens: int = 1500) -> str:
        if "strict reviewer" in system:
            return '{"ok": true, "reason": "demo mode: no AI review"}'
        if "turn a computed result" in system:
            text = messages[-1]["content"].split("Computed result:\n", 1)[-1].strip()
            if "\n" not in text:
                return f"(Demo mode) The answer is {text}."
            return f"(Demo mode) Here is the computed result:\n{text}"
        first = messages[0]["content"]
        question = first.rsplit("\n\nQuestion: ", 1)[-1]
        return f"```python\n{self._code_for(first, question)}\n```"

    # -- rule-based planning -------------------------------------------------
    @staticmethod
    def _parse_profile(profile: str):
        cols, values = [], {}
        for m in re.finditer(r"^- '(.+?)' \| (\S+) \| \d+ \| (.*)$", profile, re.MULTILINE):
            name, dtype, detail = m.groups()
            numeric = dtype.startswith(("int", "float", "uint"))
            cols.append((name, numeric))
            ex = re.search(r"e\.g\. (\[.*\])", detail)
            if ex and not numeric:
                try:
                    values[name] = [str(v) for v in ast.literal_eval(ex.group(1))]
                except (ValueError, SyntaxError):
                    pass
        return cols, values

    @staticmethod
    def _mentions(ql: str, col: str) -> bool:
        c = col.lower()
        names = {c, c.replace("_", " ")}
        return any(n in ql or n + "s" in ql for n in names)

    def _code_for(self, profile: str, question: str) -> str:
        ql = question.lower()
        cols, values = self._parse_profile(profile)
        nums = [c for c, is_num in cols if is_num and self._mentions(ql, c)]
        cats = [c for c, is_num in cols if not is_num and self._mentions(ql, c)]

        base = "df"  # optional filter such as category == 'Electronics'
        for col, vals in values.items():
            for v in vals:
                if re.search(rf"\b{re.escape(v.lower())}\b", ql):
                    base = f"df[df[{col!r}] == {v!r}]"
                    if col in cats:
                        cats.remove(col)
                    break

        highest = bool(re.search(r"\b(highest|most|maximum|max|largest|biggest|top|best)\b", ql))
        lowest = bool(re.search(r"\b(lowest|least|minimum|min|smallest|worst)\b", ql))
        avg = bool(re.search(r"\b(average|mean|avg)\b", ql))
        total = bool(re.search(r"\b(total|sum)\b", ql))
        count = bool(re.search(r"how many|number of|count", ql))

        if re.search(r"column names|what columns|which columns|list.*columns", ql):
            return "result = list(df.columns)"
        if re.search(r"missing|null|nan\b|empty", ql):
            return f"result = {base}[{nums[0]!r}].isna().sum()" if nums else "result = df.isna().sum()"
        if cats and nums:
            func = "mean" if avg else "sum"
            asc = lowest and not highest
            return f"result = {base}.groupby({cats[0]!r})[{nums[0]!r}].{func}().sort_values(ascending={asc})"
        if cats and (count or highest or lowest):
            asc = lowest and not highest
            return f"result = {base}[{cats[0]!r}].value_counts().sort_values(ascending={asc})"
        if nums:
            col = nums[0]
            if avg:
                return f"result = {base}[{col!r}].mean()"
            if total:
                return f"result = {base}[{col!r}].sum()"
            if highest:
                return f"result = {base}[{col!r}].max()"
            if lowest:
                return f"result = {base}[{col!r}].min()"
            return f"result = {base}[{col!r}].describe()"
        if count or re.search(r"\brows?\b|records|entries", ql):
            return f"result = len({base})"
        if re.search(r"\b(show|first|head|preview|sample)\b", ql):
            return "result = df.head(10)"
        return "result = df.describe()"


def make_client(provider: str | None = None, model: str | None = None) -> LLMClient:
    provider = (provider or os.getenv("CSV_QA_PROVIDER", "anthropic")).lower()
    if provider == "anthropic":
        return AnthropicClient(model)
    if provider == "ollama":
        return OllamaClient(model)
    if provider == "demo":
        return DemoClient()
    raise SystemExit(f"Unknown provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}")
