"""Two text requests posted together, with no image anywhere (story 20 control).

Story 20 only changes which requests may share a prefill step, and it never touches a
step of text rows alone. If a text answer is garbled here, the defect is not this
story's: concurrent text requests were always co-batched, so any corruption this
probe can see predates it.

Nothing but the standard library is used.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import urllib.request

PROMPTS = (
    "List the first twenty prime numbers, separated by commas.",
    "Name the first twenty Fibonacci numbers, separated by commas.",
)


def post(url: str, model: str, prompt: str) -> dict:
    body = json.dumps(
        {
            "model": model,
            "max_tokens": 120,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return {
                "status": response.status,
                "answer": json.load(response)["choices"][0]["message"]["content"].strip(),
            }
    except Exception as error:  # noqa: BLE001 - report whatever the server said
        return {"status": getattr(error, "code", 0), "answer": str(error)[:160]}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from scripts import probe_vision_turns as probe  # noqa: E402

    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    with cf.ThreadPoolExecutor(2) as pool:
        first, second = (
            pool.submit(post, url, model, prompt) for prompt in PROMPTS
        )
        results = [first.result(), second.result()]

    primes = {"2", "3", "5", "71"}
    fibs = {"0", "1", "2", "3", "5", "8", "13", "21", "610"}
    ok = []
    for index, (result, wanted) in enumerate(zip(results, (primes, fibs), strict=True)):
        words = set(result["answer"].replace(",", " ").split())
        good = result["status"] == 200 and wanted <= words
        ok.append(good)
        print(f"  {'ok ' if good else 'BAD'} {result['status']} {result['answer'][:80]!r}")
    print(f"text + text, no image: {'ok' if all(ok) else 'BAD'}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
