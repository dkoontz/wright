"""Story 04 round 5 checklist driver: one request (or a turn pair) against 127.0.0.1:8083.

Runs ON TYPHON (the server binds the node's port). Usage:
  python3 run_step.py <evidence-stem> <step>     (writes <stem>.json/.resp/.code to --out)
Steps: 02 single red, 03 red+blue, 04 blue+red, 05 three, 06 red+page, 07 red+red,
08 turns, 09 chunk-split, 10 tokens (prints usage), 11 text, 12a draft-on-3,
12b draft-off. temperature 0 everywhere; small max_tokens.
"""
import argparse
import base64
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8083/v1/chat/completions"
TWO = ("You are shown exactly two images, image 1 first and image 2 second. Answer with two "
       "lines:\nImage 1: <background color>, <text>\nImage 2: <background color>, <text>")
THREE = ("You are shown exactly three images, image 1 first, image 2 second, image 3 third. "
         "Answer with three lines:\nImage 1: <background color>, <text>\nImage 2: <background "
         "color>, <text>\nImage 3: <background color>, <text>")
FILLER = "Repeat the word ALPHA once. " * 700  # ~2100 tokens, for the chunk-split step


def img(path: str) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
            + base64.b64encode(open(path, "rb").read()).decode()}}


def post(body: dict, timeout=900):
    req = urllib.request.Request(BASE, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.time() - t0


def req(images: list[str], text: str, max_tokens: int = 64, extra: dict | None = None):
    content = [img(p) for p in images] + [{"type": "text", "text": text}]
    body = {"model": "ds41-vision", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    body.update(extra or {})
    return post(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("step")
    ap.add_argument("--out", default=".")
    ap.add_argument("--drafts", default=None, help="spec_draft_n_max override (12b)")
    ap.add_argument("--images-dir", default=".")
    a = ap.parse_args()
    P = lambda n: f"{a.images_dir}/{n}"  # noqa: E731
    red, blue, page = P("red42.png"), P("blue99.png"), P("page.png")
    if a.step == "08":
        s1, b1, dt1 = req([red], "What colour is the background and what text does this image show?", 40)
        msgs = [{"role": "user", "content": [img(red),
                {"type": "text", "text": "What colour is the background and what text does this image show?"}]},
                {"role": "assistant", "content": answer(b1)},
                {"role": "user", "content": [img(blue),
                 {"type": "text", "text": "Ignoring the second image: what colour was the background"
                  " of the FIRST image, and what text did it show? Give one line."}]}]
        s2, b2, dt2 = post({"model": "ds41-vision", "temperature": 0, "max_tokens": 40,
                            "messages": msgs})
        payloads = [json.dumps(r1(b1)), json.dumps(r1(b2))]
        codes = [s1, s2]
    else:
        spec_map = {
            "02": ([red], "What colour is the background and what text does it show?", 40),
            "03": ([red, blue], TWO, 64),
            "04": ([blue, red], TWO, 64),
            "05": ([red, blue, page], THREE, 96),
            "06": ([red, page], TWO, 64),
            "07": ([red, red], TWO, 64),
            "09": ([], TWO, 64),  # the content is built below the map
            "11": ([], "What is 17 times 23? Answer with the number only.", 24),
            "12": ([red, blue], TWO, 64),
        }[a.step[:2]]
        spec = spec_map[a.step[:2]]
        extra = {} if a.drafts is None else {"spec_draft_n_max": int(a.drafts)}
        if a.step[:2] == "09":
            # ~2000 tokens before blue, so blue's own span (about 260 tokens) CROSSES the
            # 2048-token chunk boundary: chunk 2 sees it with a negative start (the group path)
            content = [img(red), {"type": "text", "text": "Repeat the word ALPHA once. " * 260},
                       img(blue), {"type": "text", "text": TWO}]
            s, body, dt = post({"model": "ds41-vision", "temperature": 0, "max_tokens": 64,
                                "messages": [{"role": "user", "content": content}]})
        else:
            s, body, dt = req(spec[0], spec[1], spec[2], extra=extra)
        payloads = [json.dumps(r1(body))]
        codes = [s]
    for i, (p, c) in enumerate(zip(payloads, codes)):
        tag = a.stem if len(payloads) == 1 else f"{a.stem}-{i + 1}"
        with open(f"{a.out}/{tag}.json", "w") as f:
            f.write(p + "\n")
        j = json.loads(p)
        content = j.get("answer", j.get("raw", ""))
        usage = j.get("usage", {})
        with open(f"{a.out}/{tag}.resp", "w") as f:
            f.write(content + "\n")
        with open(f"{a.out}/{tag}.code", "w") as f:
            f.write(f"{c}\n")
        print(f"{tag}: HTTP {c} usage={usage}")
        print(repr(content[:300]))


def r1(body: bytes) -> dict:
    try:
        j = json.loads(body)
        return {"answer": j["choices"][0]["message"]["content"], "usage": j.get("usage", {})}
    except Exception:
        return {"raw": body.decode(errors="replace")[:800]}


def answer(body: bytes) -> str:
    try:
        return json.loads(body)["choices"][0]["message"]["content"]
    except Exception:
        return "red, HELLO 42"


main()
