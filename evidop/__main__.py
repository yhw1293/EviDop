"""Command-line entry point for the EviDop release utilities."""

import argparse
import json
from pathlib import Path

from .formulation import validate
from .inference import ADAPTER, generate, messages
from .ranking import DEFAULT_LANGUAGE_WEIGHT, fuse
from .replay import CHECKS, replay


def read_json(path):
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check nominal formulation coefficients")
    check.add_argument("input", type=Path)
    check.add_argument("--anchor", type=Path)
    score = commands.add_parser("score", help="fuse numerical and AB/BA language scores")
    score.add_argument("input", type=Path)
    score.add_argument("--language-weight", default=DEFAULT_LANGUAGE_WEIGHT)
    nlma = commands.add_parser("nlma", help="generate a mechanistic analysis for one formulation")
    nlma.add_argument("input", type=Path)
    nlma.add_argument("--adapter", default=ADAPTER)
    nlma.add_argument("--revision", help="optional Hugging Face adapter revision")
    nlma.add_argument("--max-new-tokens", type=int, default=768)
    nlma.add_argument("--prompt-only", action="store_true", help="print the prompt without loading weights")
    saved = commands.add_parser("replay", help="recompute manuscript summaries from SI tables")
    saved.add_argument("directory", type=Path)
    saved.add_argument("--section", choices=tuple(CHECKS))
    for command in (check, score, nlma, saved):
        command.add_argument("--output", type=Path, help="write results to this JSON file")
    args = parser.parse_args()

    try:
        if args.command == "replay":
            result = replay(args.directory, args.section)
        else:
            data = read_json(args.input)
            if args.command == "validate":
                result = validate(data, read_json(args.anchor) if args.anchor else None)
            elif args.command == "score":
                result = fuse(data, args.language_weight)
            elif args.prompt_only:
                result = {"messages": messages(data)}
            else:
                result = generate(data, args.adapter, args.revision, args.max_new_tokens)
        output = json.dumps(result, ensure_ascii=True, indent=2) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
