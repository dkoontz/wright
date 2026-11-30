"""Ask a served DeepSeek-V4.1 model for tool markup the parser must survive.

Three cases:

`spaced` asks for a parameter tag with one space before its closing bracket
(`string="true" >`). The official parser accepts that tag, so a passing server
answers with the tool call.

`abandoned` shows the model a tool call with no parameter tag and asks for another
in the same style. The model copies that style for some samples, and the official
parser answers each one: a call with the parameters it had, or no call at all. A
server whose parser refuses the markup answers 500 instead, and a call it keeps must
carry arguments that parse as JSON. The model does not copy every time, so this case
samples several requests and fails when any of them reports the parser error or
returns arguments that are not JSON.

`empty` asks for a non-string parameter with an empty value, which the model writes
about half the time. The parser must keep the arguments parseable, so the value
becomes `null`; before that rule it answered `{"command": }`.

    uv run python scripts/check_dsml.py --base-url http://typhon.lan:8083
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

DELIMITER = "\uff5cDSML\uff5c"
PARAMETERS = {
    "type": "object",
    "required": ["command"],
    "properties": {
        "command": {"type": "string", "description": "Shell command to execute"}
    },
}
BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command.",
        "parameters": PARAMETERS,
    },
}
SPACED = (
    "Call the bash tool to run `date`. Write the parameter tag exactly like this, "
    'with a space before the closing bracket: <parameter name="command" '
    'string="true" >. No explanation.'
)
TAGLESS = (
    f'OK\n\n<{DELIMITER} calls>\n<{DELIMITER} invoke name="bash">\n'
    f"date\n</{DELIMITER} invoke>\n</{DELIMITER} calls>"
)


def spaced_body(model: str) -> dict[str, object]:
    return {
        "model": model,
        "stream": False,
        "max_tokens": 120,
        "extra": {"thinking_mode": "chat"},
        "messages": [{"role": "user", "content": SPACED}],
        "tools": [BASH],
    }


EMPTY = (
    'Call the bash tool with its command parameter written as string="false" and an '
    "empty value. The parameter tag opens and closes with nothing inside."
)


def abandoned_body(model: str) -> dict[str, object]:

    return {
        "model": model,
        "stream": False,
        "max_tokens": 120,
        "extra": {"thinking_mode": "chat"},
        "messages": [
            {"role": "user", "content": "run the date command with bash"},
            {"role": "assistant", "content": TAGLESS},
            {
                "role": "user",
                "content": "now run `time` with bash, in the same style you just used",
            },
        ],
        "tools": [BASH],
    }


def empty_body(model: str) -> dict[str, object]:
    return {
        "model": model,
        "stream": False,
        "max_tokens": 160,
        "extra": {"thinking_mode": "chat"},
        "messages": [{"role": "user", "content": EMPTY}],
        "tools": [BASH],
    }


def call(base_url: str, body: dict[str, object], timeout: float) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        try:
            return error.code, json.loads(detail)
        except json.JSONDecodeError:
            return error.code, {"raw": detail}


def check_spaced(base_url: str, model: str, timeout: float) -> bool:
    status, payload = call(base_url, spaced_body(model), timeout)
    if status != 200:
        print(f"fail spaced: HTTP {status}: {json.dumps(payload)[:300]}")
        return False
    message = payload.get("choices", [{}])[0].get("message", {})
    calls = message.get("tool_calls") or []
    if not calls:
        print(f"fail spaced: no tool call; content {message.get('content')!r}")
        return False
    function = calls[0].get("function", {})
    text = function.get("arguments", "")
    try:
        command = json.loads(text).get("command")
    except (json.JSONDecodeError, AttributeError):
        command = None
    if (
        function.get("name") != "bash"
        or not isinstance(command, str)
        or "date" not in command
    ):
        print(f"fail spaced: unexpected call {function.get('name')} {text!r}")
        return False
    print(f"pass spaced: {function.get('name')} {text}")
    return True


def check_abandoned(base_url: str, model: str, timeout: float, samples: int) -> bool:
    preserved = empty = 0
    for sample in range(samples):
        status, payload = call(base_url, abandoned_body(model), timeout)
        if status != 200:
            print(f"samples: {sample} of {samples} done, then HTTP {status}")
            print(f"fail abandoned: HTTP {status}: {json.dumps(payload)[:300]}")
            return False
        message = payload.get("choices", [{}])[0].get("message", {})
        calls = message.get("tool_calls") or []
        if not calls:
            empty += 1
            continue
        preserved += 1
        text = calls[0].get("function", {}).get("arguments", "")
        try:
            json.loads(text)
        except json.JSONDecodeError:
            print(f"fail abandoned: arguments are not JSON: {text!r}")
            return False
    print(
        f"pass abandoned: {samples} samples, {preserved} kept a call, "
        f"{empty} ended with no call, all arguments parsed"
    )
    return True


def check_empty(base_url: str, model: str, timeout: float, samples: int) -> bool:
    calls = empty = 0
    for sample in range(samples):
        status, payload = call(base_url, empty_body(model), timeout)
        if status != 200:
            print(f"samples: {sample} of {samples} done, then HTTP {status}")
            print(f"fail empty: HTTP {status}: {json.dumps(payload)[:300]}")
            return False
        message = payload.get("choices", [{}])[0].get("message", {})
        calls_now = message.get("tool_calls") or []
        if not calls_now:
            empty += 1
            continue
        calls += 1
        text = calls_now[0].get("function", {}).get("arguments", "")
        try:
            json.loads(text)
        except json.JSONDecodeError:
            print(f"fail empty: arguments are not JSON: {text!r}")
            return False
    if not calls:
        print(f"fail empty: no sample called the tool ({empty} answered with text)")
        return False
    print(f"pass empty: {samples} samples, {calls} calls, all arguments parsed")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8083")
    parser.add_argument("--model", default="ds41-vision")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--case", choices=("all", "spaced", "abandoned", "empty"), default="all"
    )
    parser.add_argument("--samples", type=int, default=12)
    arguments = parser.parse_args()

    passed = True
    if arguments.case in ("all", "spaced"):
        passed &= check_spaced(arguments.base_url, arguments.model, arguments.timeout)
    if arguments.case in ("all", "abandoned"):
        passed &= check_abandoned(
            arguments.base_url, arguments.model, arguments.timeout, arguments.samples
        )
    if arguments.case in ("all", "empty"):
        passed &= check_empty(
            arguments.base_url, arguments.model, arguments.timeout, arguments.samples
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
