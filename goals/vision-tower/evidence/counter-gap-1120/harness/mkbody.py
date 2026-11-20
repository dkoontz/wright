#!/usr/bin/env python3
"""mkbody.py — write body-a.json, body-b.json, body-c.json (blue99 control)."""
import base64
import json


def body(img_path, text, max_tokens=32):
    url = "data:image/png;base64," + base64.b64encode(open(img_path, "rb").read()).decode()
    return {
        "model": "ds41-vision",
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": text},
            ],
        }],
    }

Q = "What color is the background and what text does the image show?"
for name, obj in [
    ("body-a", body("/tmp/red42.png", Q)),
    ("body-b", body("/tmp/red42.png", "Answer in one short line.")),
    ("body-c", body("/tmp/blue99.png", Q)),
]:
    with open("/tmp/cg1120/%s.json" % name, "w") as f:
        json.dump(obj, f)
    print(name, len(json.dumps(obj)))
