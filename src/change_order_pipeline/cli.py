from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from jsonschema.exceptions import SchemaError
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import ValidationError as PydanticValidationError

from .document import DocumentReadError
from .llm import LLMConfigurationError, LLMExtractionError
from .pipeline import extract_file, extract_file_with_trace


def _write_trace(path: str, trace: dict[str, Any]) -> None:
    trace_path = (
        Path("samples")
        / "output"
        / "traces"
        / f"{Path(path).stem}.trace.json"
    )
    try:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as exc:
        print(
            f"Warning: extraction succeeded, but trace could not be written to "
            f"'{trace_path}': {exc}",
            file=sys.stderr,
        )


def _parse_file_argument(args: list[str]) -> str:
    for arg in args:
        if arg.startswith("FILE="):
            value = arg.split("=", 1)[1].strip()
            if value:
                return value
    raise ValueError("Missing input. Usage: extract FILE=<path>")


def main() -> int:
    try:
        if len(sys.argv) >= 2 and sys.argv[1] in {"-h", "--help", "help"}:
            print(
                "Usage: extract [--trace] FILE=<path>\n"
                "Example: extract FILE=samples/input/sample_change_order.txt"
            )
            return 0
        args = sys.argv[1:]
        trace_enabled = "--trace" in args
        path = _parse_file_argument([arg for arg in args if arg != "--trace"])
        trace = None
        if trace_enabled:
            result, issues, trace = extract_file_with_trace(path)
        else:
            result, issues = extract_file(path)
        if trace is not None:
            _write_trace(path, trace)
        # stdout is reserved for the machine-readable JSON object.
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        if issues:
            print("Validation issues: " + "; ".join(issues), file=sys.stderr)
        return 0
    except (ValueError, DocumentReadError, LLMConfigurationError, LLMExtractionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (
        OSError,
        UnicodeError,
        PydanticValidationError,
        JsonSchemaValidationError,
        SchemaError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
