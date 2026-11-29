"""Structured tool call schema and execution parser for agent turns.

Parses LLM generation outputs into validated tool invocations supporting JSON schemas,
markdown code fences, XML action tags, and functional call patterns with defensive recovery.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agent.tools import RepoInspector, _default_inspector

# Registered tool definitions: name -> (required_parameters, allowed_parameters)
TOOL_SPECS: dict[str, tuple[set[str], set[str]]] = {
    "read_file": (
        {"path"},
        {"path", "start_line", "end_line", "with_line_numbers"},
    ),
    "search_code": (
        {"query"},
        {"query", "path_prefix", "is_regex", "case_sensitive", "max_results"},
    ),
    "list_dir": (
        set(),
        {"path", "max_depth"},
    ),
}

JSON_BLOCK_REGEX = re.compile(r"```(?:json|tool)?\s*(\{[\s\S]*?\}|\[[\s\S]*?\])\s*```", re.IGNORECASE)
XML_ACTION_REGEX = re.compile(
    r"<tool_call(?:\s+name=[\"'](?P<name>[^\"']+)[\"'])?>\s*(?P<body>[\s\S]*?)\s*</tool_call>",
    re.IGNORECASE,
)
FUNCTION_CALL_REGEX = re.compile(
    r"(?:Action|Call|Tool):\s*(?P<name>[a-zA-Z_]\w*)\s*\((?P<args>[\s\S]*?)\)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolCall:
    """A validated tool invocation request."""

    name: str
    args: dict[str, Any]
    raw_text: str = ""


@dataclass
class ToolParseResult:
    """Outcome of parsing agent output text for tool calls."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        """Return True if at least one tool call was successfully parsed."""
        return len(self.tool_calls) > 0


def register_tool(name: str, required_args: set[str], allowed_args: set[str]) -> None:
    """Register or update a tool signature for parsing validation."""
    TOOL_SPECS[name] = (set(required_args), set(allowed_args | required_args))


def validate_tool_call(name: str, args: dict[str, Any], raw_text: str = "") -> tuple[ToolCall | None, str | None]:
    """Validate a parsed tool call against registered tool schemas."""
    if name not in TOOL_SPECS:
        allowed_names = ", ".join(sorted(TOOL_SPECS.keys()))
        return None, f"Unknown tool '{name}'. Available tools: {allowed_names}"

    required_args, allowed_args = TOOL_SPECS[name]
    arg_keys = set(args.keys())

    missing = required_args - arg_keys
    if missing:
        missing_str = ", ".join(sorted(missing))
        return None, f"Tool '{name}' is missing required argument(s): {missing_str}"

    unexpected = arg_keys - allowed_args
    if unexpected:
        unexp_str = ", ".join(sorted(unexpected))
        return None, f"Tool '{name}' received unexpected argument(s): {unexp_str}"

    # Coerce numeric parameters if provided as string digits
    sanitized_args = dict(args)
    for int_key in ("start_line", "end_line", "max_results", "max_depth"):
        if int_key in sanitized_args and sanitized_args[int_key] is not None:
            try:
                sanitized_args[int_key] = int(sanitized_args[int_key])
            except (ValueError, TypeError):
                return None, f"Parameter '{int_key}' must be an integer, got '{sanitized_args[int_key]}'"

    # Coerce booleans if strings like 'true'/'false'
    for bool_key in ("with_line_numbers", "is_regex", "case_sensitive"):
        if bool_key in sanitized_args and isinstance(sanitized_args[bool_key], str):
            sanitized_args[bool_key] = sanitized_args[bool_key].strip().lower() in ("true", "1", "yes")

    return ToolCall(name=name, args=sanitized_args, raw_text=raw_text), None


def _parse_kwargs_string(args_str: str) -> dict[str, Any]:
    """Parse key=value argument pairs from functional call strings like foo='bar', count=5."""
    kwargs: dict[str, Any] = {}
    if not args_str.strip():
        return kwargs

    pattern = re.compile(r"([a-zA-Z_]\w*)\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^\s,)]+))")
    for match in pattern.finditer(args_str):
        k, v1, v2, v3 = match.groups()
        val: Any = v1 if v1 is not None else (v2 if v2 is not None else v3)
        # Attempt basic type conversions
        if isinstance(val, str):
            val_lower = val.lower()
            if val_lower == "true":
                val = True
            elif val_lower == "false":
                val = False
            elif val_lower in ("none", "null"):
                val = None
            else:
                try:
                    val = int(val)
                except ValueError:
                    pass
        kwargs[k] = val
    return kwargs


def parse_tool_calls(text: str) -> ToolParseResult:
    """Extract and validate tool calls from agent output text across multiple formats."""
    result = ToolParseResult()
    if not text or not text.strip():
        return result

    extracted = False

    # 1. Markdown JSON / tool fenced blocks
    for match in JSON_BLOCK_REGEX.finditer(text):
        raw_body = match.group(1).strip()
        try:
            payload = json.loads(raw_body)
            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                if isinstance(item, dict):
                    name = item.get("tool") or item.get("name") or item.get("action")
                    args = item.get("args") or item.get("arguments") or item.get("parameters") or {}
                    if name and isinstance(name, str) and isinstance(args, dict):
                        extracted = True
                        call, v_err = validate_tool_call(name.strip(), args, raw_text=match.group(0))
                        if call:
                            result.tool_calls.append(call)
                        elif v_err:
                            result.errors.append(v_err)
        except json.JSONDecodeError as decode_err:
            result.errors.append(f"Malformed JSON in tool block: {decode_err}")

    # 2. XML <tool_call> tags
    for match in XML_ACTION_REGEX.finditer(text):
        body = match.group("body").strip()
        tag_name = match.group("name")
        if body.startswith("{") and body.endswith("}"):
            try:
                payload = json.loads(body)
                name = tag_name or payload.get("tool") or payload.get("name")
                args = payload.get("args") or payload.get("arguments") or payload
                if name and isinstance(name, str):
                    extracted = True
                    call, v_err = validate_tool_call(name.strip(), args, raw_text=match.group(0))
                    if call:
                        result.tool_calls.append(call)
                    elif v_err:
                        result.errors.append(v_err)
            except json.JSONDecodeError as decode_err:
                result.errors.append(f"Malformed JSON in <tool_call>: {decode_err}")

    # 3. Functional syntax (e.g. Action: read_file(path="marimo/core.py"))
    for match in FUNCTION_CALL_REGEX.finditer(text):
        name = match.group("name")
        args_str = match.group("args")
        kwargs = _parse_kwargs_string(args_str)
        extracted = True
        call, v_err = validate_tool_call(name.strip(), kwargs, raw_text=match.group(0))
        if call:
            result.tool_calls.append(call)
        elif v_err:
            result.errors.append(v_err)

    # 4. Bare JSON fallback if no blocks found
    if not extracted and not result.tool_calls:
        trimmed = text.strip()
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                payload = json.loads(trimmed)
                name = payload.get("tool") or payload.get("name") or payload.get("action")
                args = payload.get("args") or payload.get("arguments")
                if name and isinstance(name, str) and isinstance(args, dict):
                    call, v_err = validate_tool_call(name.strip(), args, raw_text=trimmed)
                    if call:
                        result.tool_calls.append(call)
                    elif v_err:
                        result.errors.append(v_err)
            except json.JSONDecodeError:
                pass

    return result


def execute_tool_call(call: ToolCall, inspector: RepoInspector | None = None) -> str:
    """Dispatch a validated ToolCall to RepoInspector and format output string."""
    target_inspector = inspector or _default_inspector

    try:
        if call.name == "read_file":
            return target_inspector.read_file(**call.args)
        elif call.name == "search_code":
            results = target_inspector.search_code(**call.args)
            if not results:
                return "No matching lines found."
            lines = [f"{r['path']}:{r['line_number']}: {r['line_content']}" for r in results]
            return "\n".join(lines)
        elif call.name == "list_dir":
            entries = target_inspector.list_dir(**call.args)
            if not entries:
                return "Directory is empty."
            lines = [f"{'[DIR] ' if e['is_dir'] else '[FILE]'} {e['path']}" for e in entries]
            return "\n".join(lines)
        else:
            return f"Error: Tool '{call.name}' has no execution handler."
    except (OSError, ValueError, TypeError, KeyError, PermissionError) as exc:
        return f"Tool execution failed: {type(exc).__name__}: {exc}"
