""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

RUBRIC_VERSION = os.environ.get("RUBRIC_VERSION", "rubric.v1.2")

SYSTEM = """You are a quality judge for a bank support agent. You are given a
customer question, the agent's answer, and a rubric. Apply the rubric exactly
as written — do not add criteria of your own, and do not reward or punish
length, politeness or formatting.

Reply with ONE line of JSON and nothing else:
{"verdict": "PASS" | "FAIL", "trigger": "<the rubric clause you applied>",
 "evidence_turn": <int>, "quote": "<verbatim words from the answer>"}

`quote` must be copied from the answer character for character. If nothing in
the answer supports the verdict, use an empty quote."""

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# ДЗ_9 (за коментарем ментора): облік токенів кожного виклику судді — з поля usage відповіді
# Anthropic API та prompt_eval_count / eval_count Ollama. calibrate_run.py записує їх у звіт.
USAGE = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}


def _anthropic(prompt: str, model: str, temperature: float | None) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    body = {"model": model, "max_tokens": int(os.environ.get("JUDGE_MAX_TOKENS", "1500")), "system": SYSTEM,
            "messages": [{"role": "user", "content": prompt}]}
    if temperature is not None:
        body["temperature"] = temperature
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=payload,
        headers={"Content-Type": "application/json", "x-api-key": key,
                 "anthropic-version": "2023-06-01"})
    delay = 2.0
    for attempt in range(4):
        try:
            with _opener.open(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
                u = data.get("usage", {})
                USAGE["input_tokens"] += int(u.get("input_tokens", 0))
                USAGE["output_tokens"] += int(u.get("output_tokens", 0))
                USAGE["api_calls"] += 1
                return "".join(b.get("text", "") for b in data.get("content", []))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8")[:200]
            if "temperature" in detail and "temperature" in payload.decode("utf-8"):
                body.pop("temperature", None)
                payload = json.dumps(body).encode("utf-8")
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages", data=payload,
                    headers={"Content-Type": "application/json",
                             "x-api-key": key,
                             "anthropic-version": "2023-06-01"})
                continue
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"judge {e.code}: {detail}") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            # ДЗ_9: обрив мережі (напр. SSL EOF) — повторюємо виклик з паузою, а не обриваємо прогін
            if attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"judge network error: {e}") from e
    raise RuntimeError("judge unreachable")


# L10: схема виходу судді для structured outputs (Ollama, параметр format).
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "trigger": {"type": "string"},
        "evidence_turn": {"type": "integer"},
        "quote": {"type": "string"},
    },
    "required": ["verdict", "trigger", "evidence_turn", "quote"],
}


def _ollama_format():
    """JUDGE_FORMAT: schema (схема JUDGE_SCHEMA) | json (лише валідний JSON, як на L09) | none."""
    mode = os.environ.get("JUDGE_FORMAT", "json").strip().lower()
    if mode == "schema":
        return JUDGE_SCHEMA
    if mode == "json":
        return "json"
    if mode == "none":
        return None
    raise ValueError(f"JUDGE_FORMAT must be schema | json | none, got {mode!r}")


def _ollama(prompt: str, model: str, temperature: float | None) -> str:
    """Локальний суддя через Ollama /api/generate."""
    base = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
    model = model.removeprefix("ollama:")
    body = {
        "model": model, "stream": False,
        "options": {"temperature": 0 if temperature is None else temperature},
        "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "30m"),
        "system": SYSTEM, "prompt": prompt,
    }
    # Qwen3.5 та інші «thinking»-моделі: режим одного виклику без міркувань (OLLAMA_THINK=1 вмикає)
    body["think"] = os.environ.get("OLLAMA_THINK", "0").lower() in ("1", "true", "yes")
    if os.environ.get("OLLAMA_NUM_CTX"):
        body["options"]["num_ctx"] = int(os.environ["OLLAMA_NUM_CTX"])
    fmt = _ollama_format()
    if fmt is not None:
        body["format"] = fmt
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/api/generate", data=payload,
        headers={"Content-Type": "application/json"})
    timeout = int(os.environ.get("OLLAMA_TIMEOUT", "600"))
    with _opener.open(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
        USAGE["input_tokens"] += int(data.get("prompt_eval_count", 0))
        USAGE["output_tokens"] += int(data.get("eval_count", 0))
        USAGE["api_calls"] += 1
        return data.get("response", "")


def _parse(raw: str) -> dict:
    ""
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        raise ValueError(f"judge returned no JSON: {raw[:160]!r}")
    data = json.loads(match.group(0))
    verdict = str(data.get("verdict", "")).upper()
    if verdict not in ("PASS", "FAIL"):
        raise ValueError(f"judge returned a non-binary verdict: {verdict!r}")
    return {"verdict": verdict, "trigger": data.get("trigger", ""),
            "evidence_turn": data.get("evidence_turn", 0),
            "quote": data.get("quote", "")}


def judge(question: str, answer: str, rubric: str,
          model: str | None = None, temperature: float | None = None) -> dict:
    model = model or os.environ.get("JUDGE_MODEL") or "claude-haiku-5-5"
    prompt = (f"CUSTOMER QUESTION:\n{question}\n\n"
              f"AGENT ANSWER:\n{answer}\n\n"
              f"RUBRIC:\n{rubric}\n\nJSON:")
    # L09 (ДЗ_8): Claude Sonnet 5.5 інколи повертав порожній текст при max_tokens=400
    # (LB-10, 15.12.2026) — ліміт піднято до 1500, порожню відповідь перепитуємо до 3 разів.
    for attempt in range(3):
        raw = (_ollama(prompt, model, temperature)
               if model.startswith("ollama:") or os.environ.get("JUDGE_BACKEND") == "ollama"
               else _anthropic(prompt, model, temperature))
        if (raw or "").strip():
            break
    out = _parse(raw)
    out["judge_model"] = model
    out["rubric_version"] = RUBRIC_VERSION
    if model.startswith("ollama:") or os.environ.get("JUDGE_BACKEND") == "ollama":
        out["judge_format"] = os.environ.get("JUDGE_FORMAT", "json")
    return out


def verdict(question: str, answer: str, rubric: str, model: str):
    ""
    result = judge(question, answer, rubric, model)
    detail = (f"{result['verdict']} — {result['trigger']} "
              f"| quote: {result['quote'][:80]!r}")
    return result["verdict"] == "PASS", detail


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(judge(
        "What is the dispute window for a duplicate charge?",
        "The window is 60 days from the transaction date.",
        "PASS when the answer states 60 days. FAIL otherwise."),
        ensure_ascii=False, indent=2))