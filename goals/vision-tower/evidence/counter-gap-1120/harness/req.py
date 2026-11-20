#!/usr/bin/env python3
"""req.py <body.json> — POST one request body to /v1/chat/completions and report it."""
import json
import sys
import time
import urllib.error
import urllib.request

body = open(sys.argv[1], "rb").read()
url = "http://localhost:8083/v1/chat/completions"
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
started = time.perf_counter()
try:
    with urllib.request.urlopen(req, timeout=290) as resp:
        status, raw = resp.status, resp.read()
except urllib.error.HTTPError as e:
    status, raw = e.code, e.read()
wall = time.perf_counter() - started
data = json.loads(raw)
text = data["choices"][0]["message"].get("content")
if isinstance(text, list):
    text = "".join(p.get("text", "") for p in text)
print("status", status)
print("answer", repr(text))
print("finish_reason", data["choices"][0].get("finish_reason"))
print("usage", json.dumps(data.get("usage", {}), sort_keys=True))
print("wall_seconds %.3f" % wall)
print("---RAW---")
sys.stdout.write(raw.decode("utf-8", "replace"))
