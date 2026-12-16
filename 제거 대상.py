import ast
import json
import math
import operator
import os
import sys
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


API_URL = "https://api.openai.com/v1/chat/completions"
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
MAX_TOOL_ROUNDS = 8
MAX_NUMBER = 1e100

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "An arithmetic expression, such as (12 + 3) * 4",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
]

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node):
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Only numbers are allowed.")
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponents must be between -100 and 100.")
        value = _BINARY_OPERATORS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value = _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    else:
        raise ValueError("That expression contains an unsupported operation.")

    if not math.isfinite(float(value)) or abs(value) > MAX_NUMBER:
        raise ValueError("The result is too large.")
    return value


def _calculate(expression):
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Provide a non-empty arithmetic expression.")
    if len(expression) > 200:
        raise ValueError("The expression is too long.")
    return _evaluate(ast.parse(expression, mode="eval").body)


def _run_tool(name, arguments):
    try:
        args = json.loads(arguments)
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        if name == "calculate":
            return str(_calculate(args.get("expression")))
        if name == "get_current_time":
            return datetime.now().astimezone().isoformat(timespec="seconds")
        return f"Unknown tool: {name}"
    except (json.JSONDecodeError, OverflowError, SyntaxError, ValueError, ZeroDivisionError) as error:
        return f"Tool error: {error}"


def _request_openai(messages, api_key):
    payload = json.dumps(
        {"model": MODEL, "messages": messages, "tools": TOOLS, "tool_choice": "auto"}
    ).encode("utf-8")
    request = Request(
        API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API returned HTTP {error.code}: {details}") from error
    except URLError as error:
        raise RuntimeError(f"Could not connect to the OpenAI API: {error.reason}") from error
    except TimeoutError as error:
        raise RuntimeError("The OpenAI API request timed out after 60 seconds.") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("The OpenAI API returned invalid JSON.") from error


def _ask_agent(messages, api_key):
    for _ in range(MAX_TOOL_ROUNDS):
        response = _request_openai(messages, api_key)
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("The OpenAI API returned an unexpected response.") from error

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            content = message.get("content")
            if not isinstance(content, str):
                raise RuntimeError("The OpenAI API returned no text response.")
            return content

        messages.append(
            {
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": tool_calls,
            }
        )
        for tool_call in tool_calls:
            function = tool_call["function"]
            result = _run_tool(function["name"], function["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )

    raise RuntimeError(f"The agent reached its {MAX_TOOL_ROUNDS}-round tool limit.")


def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the OPENAI_API_KEY environment variable before starting the agent."
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Use the available tools when they help "
                "answer the user's question. Reply in the user's language."
            ),
        }
    ]
    print(f"Simple AI agent ({MODEL}). Type 'exit' or 'quit' to stop.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except EOFError:
            print()
            return
        if user_input.lower() in {"exit", "quit"}:
            return
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        print(f"\nAgent: {_ask_agent(messages, api_key)}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
