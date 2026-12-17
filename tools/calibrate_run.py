"""calibrate_run.py: прогнати суддю N разів по ЗАПИСАНИХ відповідях і порахувати
самоузгодженість та узгодженість з інтервалом Вілсона.

Запуск у контейнері з кореня репозиторію (де лежать judge.py і sets/):
  docker compose run --rm --entrypoint python eval tools/calibrate_run.py l09_labels
  (JUDGE_MODEL у .env; необов'язково: RUNS=5, TEMP=0.7, GROUP_BY_DISPUTED=1)

Чому не runner.py: для assertion "judge" ранер судить свіжу відповідь агента на `input`
і бере лише останній з runs. Тут судиться саме `answer_under_test`.
"""
import hashlib, json, os, sys, time
from collections import Counter
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from judge import judge, USAGE  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h, h


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "l09_labels"
    path = ROOT / "sets" / f"{name}.jsonl"
    runs = int(os.environ.get("RUNS", "5"))
    temp = float(os.environ["TEMP"]) if os.environ.get("TEMP") else None
    model = os.environ.get("JUDGE_MODEL", "")
    if not model or model == "not-used":
        sys.exit("JUDGE_MODEL не задано (див. .env)")
    if not path.exists():
        sys.exit(f"Немає sets/{name}.jsonl. Це ваш розмічений набір: скопіюйте "
                 f"sets/{name}.lab.jsonl у sets/{name}.jsonl і поставте label кожному кейсу "
                 f"(крок 3 лабораторної), тоді запускайте скрипт.")
    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("//")]
    cases = [c for c in cases if c["additional_metadata"].get("assertion") == "judge"]
    missing = [c["id"] for c in cases if "label" not in c["additional_metadata"]]
    if missing:
        sys.exit(f"немає label (розмітьте набір до прогону судді): {missing}")

    rows = []
    calls = errors = quotes_found = 0
    t_start = time.time()
    for c in cases:
        m = c["additional_metadata"]
        vs, quotes, triggers = [], [], []
        for _ in range(runs):
            calls += 1
            try:
                r = judge(c["input"], c["answer_under_test"], m["rubric"], model, temp)
            except ValueError as e:  # L10: невалідний JSON / не PASS-FAIL → ERROR, прогін не падає
                errors += 1
                vs.append("ERROR"); quotes.append(""); triggers.append(""); print(f"  {c['id']}: ERROR {e}")
                continue
            vs.append(r["verdict"]); quotes.append(r["quote"]); triggers.append(r.get("trigger", ""))
            # L10: рівень 3 драбини — цитата має бути підрядком записаної відповіді агента
            q = (r["quote"] or "").strip()
            if q and q in c["answer_under_test"]:
                quotes_found += 1
        major = Counter(vs).most_common(1)[0][0]
        rows.append({"id": c["id"], "label": m["label"], "disputed": bool(m.get("disputed")),
                     "verdicts": vs, "majority": major, "stable": len(set(vs)) == 1,
                     "agree": major == m["label"], "quote_sample": quotes[0],
                     "triggers": triggers, "quotes": quotes,
                     "quotes_found": sum(1 for q in quotes
                                         if q.strip() and q.strip() in c["answer_under_test"])})
        print(f'{c["id"]:<8} мітка {m["label"]:<4} вердикти {"".join(v[0] for v in vs)}'
              f'  більшість {major:<4} {"збіг" if major == m["label"] else "РОЗБІГ"}'
              f'{"" if len(set(vs)) == 1 else "  (нестабільний)"}')

    elapsed = round(time.time() - t_start, 1)
    n = len(rows)
    stable = sum(r["stable"] for r in rows)
    agree = sum(r["agree"] for r in rows)
    print(f"\nсамоузгодженість: {stable} з {n}")
    p, lo, hi, h = wilson(agree, n)
    print(f"узгодженість:     {agree} з {n} = {p:.2f}, 95 % інтервал {lo:.2f}–{hi:.2f}  →  ±{h:.2f}")
    groups = {}
    for r in rows:
        g = "спірні" if r["disputed"] else ("очевидні " + r["label"])
        groups.setdefault(g, [0, 0]); groups[g][1] += 1; groups[g][0] += r["agree"]
    for g, (k, t) in sorted(groups.items()):
        print(f"  {g:<16} збіглося {k} з {t}")
    print(f"без валідного JSON (ERROR): {errors} з {calls} викликів")
    print(f"цитату знайдено у відповіді: {quotes_found} з {calls} викликів")
    print(f"час прогону: {elapsed} с, викликів {calls}, середній виклик {elapsed / max(calls, 1):.2f} с")
    local = model.startswith("ollama:") or os.environ.get("JUDGE_BACKEND") == "ollama"
    price_in = 0.0 if local else float(os.environ.get("JUDGE_PRICE_IN", "0"))
    price_out = 0.0 if local else float(os.environ.get("JUDGE_PRICE_OUT", "0"))
    cost = USAGE["input_tokens"] / 1e6 * price_in + USAGE["output_tokens"] / 1e6 * price_out
    print(f"токени: вхід {USAGE['input_tokens']}, вихід {USAGE['output_tokens']} (викликів API {USAGE['api_calls']}); "
          f"ціна за прайсом ${price_in}/${price_out} за 1 млн → ${cost:.4f}")

    out = {"set": name, "set_hash": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
           "judge_model": model, "temperature": temp, "runs": runs,
           # ДЗ_8: версії рубрики з кейсів набору, щоб заява звірялася зі звітом
           "rubric_versions": sorted({c["additional_metadata"].get("rubric_version", "") for c in cases}),
           "ran_at": datetime.now(timezone.utc).isoformat(),
           "self_consistency": [stable, n], "agreement": [agree, n],
           "agreement_wilson": [round(lo, 3), round(hi, 3)],
           # L10: формат виклику, час і перевірка цитати кодом
           "judge_format": os.environ.get("JUDGE_FORMAT", "json") if model.startswith("ollama:") else "n/a (cloud)",
           "calls": calls, "errors": errors, "quotes_found": [quotes_found, calls],
           "elapsed": elapsed, "t_call_mean": round(elapsed / max(calls, 1), 2),
           # ДЗ_9: токени з відповідей моделі й ціна за прайсом (USD за 1 млн токенів; для локальної моделі 0)
           "tokens": {"input": USAGE["input_tokens"], "output": USAGE["output_tokens"],
                      "api_calls": USAGE["api_calls"]},
           "price_usd_per_mtok": {"input": price_in, "output": price_out},
           "cost_usd": round(USAGE["input_tokens"] / 1e6 * price_in + USAGE["output_tokens"] / 1e6 * price_out, 4),
           "cases": rows}
    rep = ROOT / "reports"; rep.mkdir(exist_ok=True)
    f = rep / f"calibration-{name}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("звіт:", f.relative_to(ROOT))


if __name__ == "__main__":
    main()