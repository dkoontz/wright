"""One text request and one image request posted together (story 20, criterion 3).

The scheduler gives a media-carrying request a prefill step of its own, so the text
request waits one step rather than sharing it. Both must still be served, and neither
may lose content: the image answer must name its own label, and the text answer must be
a real continuation of its own prompt.

Nothing but the standard library is used.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from scripts import probe_vision_turns as probe  # noqa: E402

LABEL = "55"
TEXT_PROMPT = "List the first twenty prime numbers, separated by commas."
FILLER = "Please note this context line. " * 300


def post(url: str, model: str, content: object, max_tokens: int) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [{"role": "user", "content": content}],
        }
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return {
                "status": response.status,
                "answer": json.load(response)["choices"][0]["message"]["content"].strip(),
                "seconds": time.time() - start,
            }
    except Exception as error:  # noqa: BLE001 - report whatever the server said
        return {"status": getattr(error, "code", 0), "answer": str(error)[:160]}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--size", default="1280x800")
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="run the text request alone, as the control for a garbled answer",
    )
    parser.add_argument(
        "--stagger",
        type=float,
        default=0.0,
        help="seconds to hold the text request back, so the image prefills first "
        "and the two only ever share a DECODE step",
    )
    parser.add_argument(
        "--text-words",
        type=int,
        default=0,
        help="words of filler to prepend to the text prompt, to push its token "
        "positions past the image span the other request's merge test uses",
    )
    args = parser.parse_args()

    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    parts = tuple(int(part) for part in args.size.lower().split("x"))
    background = probe.PALETTE[3][1]
    image_part = probe.image_part(probe.labeled_png(parts[0], parts[1], background, LABEL))

    prompt = (
        (FILLER * (args.text_words // 300) if args.text_words else "") + TEXT_PROMPT
    )

    def delayed_text() -> dict:
        time.sleep(args.stagger)
        return post(url, model, [{"type": "text", "text": prompt}], 120)

    if args.text_only:
        text_result = post(url, model, [{"type": "text", "text": TEXT_PROMPT}], 120)
        image_result: dict[str, Any] = {"status": 0, "answer": ""}
    else:
        with cf.ThreadPoolExecutor(2) as pool:
            image = pool.submit(
                post,
                url,
                model,
                [
                    image_part,
                    {
                        "type": "text",
                        "text": "What number is written in the image? Number only.",
                    },
                ],
                8,
            )
            text = pool.submit(delayed_text)
            image_result, text_result = image.result(), text.result()

    image_ok = args.text_only or (
        image_result["status"] == 200 and image_result["answer"].strip() == LABEL
    )
    # The twentieth prime is 71. It must appear as a whole word, so that a garbled
    # "171717" cannot pass as a substring match.
    words = text_result["answer"].replace(",", " ").split()
    text_ok = text_result["status"] == 200 and "71" in words
    # The image's label must not appear in the text answer at all. "55" inside a
    # prime list means the text row read the image row's content.
    contaminated = LABEL in words
    print(f"  image status {image_result['status']} answer {image_result['answer']!r}")
    print(f"  text  status {text_result['status']} answer {text_result['answer'][:90]!r}")
    print(
        f"mixed step: image {'ok ' if image_ok else 'BAD'} (wants {LABEL}),"
        f" text {'ok ' if text_ok else 'BAD'} (wants 71 as a word),"
        f" contamination {'YES' if contaminated else 'none'}"
    )
    return 0 if image_ok and text_ok and not contaminated else 1


if __name__ == "__main__":
    sys.exit(main())
