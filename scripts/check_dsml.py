"""Ask a served DeepSeek-V4.1 model for tool markup the parser must tolerate.

The prompt steers the model to put one space before the parameter tag's closing
bracket (`string="true" >`). The official DeepSeek parser accepts that tag, so a
passing server answers with the tool call. A server whose parser demands the exact
bytes answers 500 with "DeepSeek emitted malformed DSML tool markup".

    uv run python scripts/check_dsml.py --base-url http://typhon.lan:8083
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

PROMPT = (
    "Call the bash tool to run `date`. Write the parameter tag exactly like this, "
    'with a space before the closing bracket: <parameter name="command" '
    'string="true" >. No explanation.'
)

BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command.",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"}
            },
        },
    },
}


def request_body(model: str) -> dict[str, object]:
    return {
        "model": model,
        "stream": False,
        "max_tokens": 120,
        "extra": {"thinking_mode": "chat"},
        "messages": [{"role": "user", "content": PROMPT}],
        "tools": [BASH],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8083")
    parser.add_argument("--model", default="ds41-vision")
    parser.add_argument("--timeout", type=float, default=300.0)
    arguments = parser.parse_args()

    url = f"{arguments.base_url.rstrip('/')}/v1/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(request_body(arguments.model)).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=arguments.timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        print(f"fail: HTTP {error.code}: {detail[:400]}")
        return 1
    except (TimeoutError, urllib.error.URLError) as error:
        print(f"fail: {error}")
        return 1

    message = payload.get("choices", [{}])[0].get("message", {})
    calls = message.get("tool_calls") or []
    if not calls:
        print(f"fail: no tool call; content {message.get('content')!r}")
        return 1
    function = calls[0].get("function", {})
    name = function.get("name")
    text = function.get("arguments", "")
    try:
        command = json.loads(text).get("command")
    except (json.JSONDecodeError, AttributeError):
        command = None
    if name != "bash" or not isinstance(command, str) or "date" not in command:
        print(f"fail: unexpected call {name} {text!r}")
        return 1
    print(f"pass: {name} {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
