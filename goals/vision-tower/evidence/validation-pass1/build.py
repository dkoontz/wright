"""Build request JSON files in /tmp/vp1. Usage: build.py <case> [n]"""
import base64
import json
import sys


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def dataurl(path, mime="image/png"):
    return f"data:{mime};base64,{b64(path)}"


def img(path, mime="image/png"):
    return {"type": "image_url", "image_url": {"url": dataurl(path, mime)}}


def text(t):
    return {"type": "text", "text": t}


def dump(name, messages, max_tokens=48, **kw):
    body = {
        "model": "ds41-vision",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    body.update(kw)
    json.dump(body, open(f"{name}.json", "w"))
    print(name, "request bytes", len(json.dumps(body)))


case = sys.argv[1]

if case == "03a":  # not base64
    dump(
        "03a",
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,!!!not-base64!!!"},
                    },
                    text("What is in this image?"),
                ],
            }
        ],
    )
elif case == "03b":  # truncated png
    d = dataurl("red42.png")[:1200]
    dump(
        "03b",
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": d}},
                    text("What is in this image?"),
                ],
            }
        ],
    )
elif case == "03c":  # zero-byte payload
    dump(
        "03c",
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
                    text("What is in this image?"),
                ],
            }
        ],
    )
elif case == "03d":  # text/plain data url
    dump(
        "03d",
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:text/plain;base64,"
                            + base64.b64encode(b"hello").decode()
                        },
                    },
                    text("What is in this image?"),
                ],
            }
        ],
    )
elif case == "03e":  # 1x1 image
    dump(
        "03e",
        [{"role": "user", "content": [img("one.png"), text("What color is this image?")]}],
        max_tokens=32,
    )
elif case == "03f":  # ~20 MB image
    dump(
        "03f",
        [{"role": "user", "content": [img("big.png"), text("Describe this image.")]}],
        max_tokens=32,
    )
elif case == "03g":  # remote url
    dump(
        "03g",
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                    text("What is in this image?"),
                ],
            }
        ],
    )
elif case == "04a":  # two images
    dump(
        "04a",
        [
            {
                "role": "user",
                "content": [
                    img("red42.png"),
                    img("blue99.png"),
                    text("Two images. For each one, say the background color and the text it shows."),
                ],
            }
        ],
        max_tokens=160,
    )
elif case == "04b":  # three images
    dump(
        "04b",
        [
            {
                "role": "user",
                "content": [
                    img("red42.png"),
                    img("blue99.png"),
                    img("page.png"),
                    text("Three images. For each, in order, give the background color and the text."),
                ],
            }
        ],
        max_tokens=200,
    )
elif case == "05a":  # image in turn 1, assistant turn, text follow-up
    dump(
        "05a",
        [
            {"role": "user", "content": [img("blue99.png"), text("What does this image show?")]},
            {"role": "assistant", "content": "It shows text on a colored background."},
            {
                "role": "user",
                "content": "What color was the background in my first message? Answer in one short sentence.",
            },
        ],
        max_tokens=48,
    )
elif case == "05b":  # image earlier plus a second text question
    dump(
        "05b",
        [
            {"role": "user", "content": [img("red42.png"), text("What does this image show?")]},
            {"role": "assistant", "content": "It shows white text on a colored background."},
            {
                "role": "user",
                "content": "What number appeared in the image, and what color was the background?",
            },
        ],
        max_tokens=64,
    )
elif case == "06a":  # one image, short text, to read prompt_tokens
    dump(
        "06a",
        [{"role": "user", "content": [img("red42.png"), text("What does this image show?")]}],
        max_tokens=1,
    )
elif case.startswith("06b"):  # large text plus one image
    n = int(sys.argv[2])
    pad = "The quick brown fox jumps over the lazy dog. "
    body_text = (pad * (n // len(pad) + 1))[:n]
    dump(
        "06b",
        [
            {
                "role": "user",
                "content": [
                    text(body_text),
                    img("red42.png"),
                    text("Answer with one word: ok"),
                ],
            }
        ],
        max_tokens=1,
    )
elif case == "07a":
    dump(
        "07a",
        [
            {
                "role": "user",
                "content": [
                    img("page.png"),
                    text("What text appears in this image?"),
                ],
            }
        ],
        max_tokens=32,
    )
elif case == "07b":
    dump(
        "07b",
        [
            {
                "role": "user",
                "content": [
                    img("page.png"),
                    text("How many words of text are in this image?"),
                ],
            }
        ],
        max_tokens=24,
    )
elif case == "12a":
    dump(
        "12a",
        [
            {
                "role": "user",
                "content": [
                    img("red42.png"),
                    text("What color is the background and what text does the image show?"),
                ],
            }
        ],
        max_tokens=48,
    )
elif case == "12b":
    dump(
        "12b",
        [
            {
                "role": "user",
                "content": [
                    img("blue99.png"),
                    text("What color is the background and what text does the image show?"),
                ],
            }
        ],
        max_tokens=48,
    )
elif case == "12c":
    dump(
        "12c",
        [
            {
                "role": "user",
                "content": [img("page.png"), text("What text appears on this page?")],
            }
        ],
        max_tokens=48,
    )
elif case == "txt":
    dump("txt", [{"role": "user", "content": "Say ok."}], max_tokens=1)
else:
    sys.exit("unknown case")
