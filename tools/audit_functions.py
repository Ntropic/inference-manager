#!/usr/bin/env python3
"""Inventory comment-tagged functions without importing application code."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import itertools
import json
import sys
import tokenize
import tomllib
from collections import Counter
from pathlib import Path

CATEGORIES = ("purpose", "effects", "role")


def load_vocabulary(path: Path) -> dict:
    with path.open("rb") as stream:
        vocabulary = tomllib.load(stream)
    if set(vocabulary) != {"paths", *CATEGORIES}:
        raise ValueError("tag file must define paths, purpose, effects and role")
    if not isinstance(vocabulary["paths"], list) or not vocabulary["paths"] or not all(
        isinstance(item, str) and item for item in vocabulary["paths"]
    ):
        raise ValueError("paths must be a non-empty list of source paths")
    for category in CATEGORIES:
        values = vocabulary[category]
        if not isinstance(values, dict) or not values or not all(
            isinstance(description, str) and description for description in values.values()
        ):
            raise ValueError(f"{category} must map allowed tags to descriptions")
    return vocabulary


def parse_tags(comment: str, vocabulary: dict) -> tuple[dict, list[str]]:
    tags, errors = {}, []
    for field in comment.removeprefix("# audit:").split(";"):
        key, separator, value = field.strip().partition("=")
        if not separator or key not in CATEGORIES:
            errors.append(f"unknown or malformed tag category: {field.strip()!r}")
            continue
        if key in tags:
            errors.append(f"duplicate tag category: {key}")
            continue
        values = [item.strip() for item in value.split(",")]
        if len(set(values)) != len(values):
            errors.append(f"duplicate values for {key}")
        tags[key] = sorted(set(values))
        for item in tags[key]:
            if item not in vocabulary[key]:
                errors.append(f"out-of-vocabulary tag: {key}={item!r}")
    for key in CATEGORIES:
        if key not in tags:
            errors.append(f"missing tag category: {key}")
    if "pure" in tags.get("effects", []) and len(tags["effects"]) != 1:
        errors.append("effects=pure cannot be combined with other effects")
    if "role" in tags and len(tags["role"]) != 1:
        errors.append("exactly one role is required")
    return tags, errors


def definitions(tree: ast.AST, prefix: str = ""):
    """Keep lexical ownership, including methods and nested callbacks."""
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qualified = f"{prefix}.{child.name}" if prefix else child.name
            if not isinstance(child, ast.ClassDef):
                yield qualified, child
            yield from definitions(child, qualified)
        else:
            yield from definitions(child, prefix)


def local_nodes(node: ast.AST):
    """Calls in nested functions belong to their own inventory entries."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from local_nodes(child)


def scan(root: Path, vocabulary: dict) -> dict:
    functions, diagnostics, paths = [], [], set()
    references = Counter()

    def diagnose(path, line, code, message):
        diagnostics.append(dict(path=path, line=line, code=code, message=message))

    for selected in vocabulary["paths"]:
        path = root / selected
        if not path.resolve().is_relative_to(root.resolve()):
            diagnose(selected, 0, "outside-root", "source path resolves outside selected root")
        elif not path.exists():
            diagnose(selected, 0, "missing-path", "configured source path does not exist")
        elif path.is_dir():
            paths.update(path.rglob("*.py"))
        else:
            paths.add(path)
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        if not path.resolve().is_relative_to(root.resolve()):
            diagnose(relative, 0, "outside-root", "source path resolves outside selected root")
            continue
        try:
            with tokenize.open(path) as stream:
                source = stream.read()
            tree = ast.parse(source, filename=relative)
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
            source_lines = source.splitlines()
            comments = {
                token.start[0]: (token.string.strip(), token.start[1])
                for token in tokens
                if token.type == tokenize.COMMENT and token.string.startswith("# audit:")
            }
            decorators = [token.start for token in tokens if token.type == tokenize.OP and token.string == "@"
                          and not source_lines[token.start[0] - 1][:token.start[1]].strip()]
        except (OSError, SyntaxError, UnicodeError, tokenize.TokenError) as exc:
            diagnose(relative, 0, "parse-error", str(exc))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                references[node.id] += 1
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                references[node.attr] += 1
            elif isinstance(node, ast.ImportFrom):
                references.update(alias.name for alias in node.names)
        entries = list(definitions(tree))
        name_counts = Counter(name for name, _node in entries)
        for name, node in entries:
            line = node.lineno
            if node.decorator_list:
                first = min(item.lineno for item in node.decorator_list)
                line = max(row for row, column in decorators if column == node.col_offset and row <= first)
            comment = comments.pop(line - 1, None)
            if comment is None:
                tags, errors = {}, ["missing audit comment immediately above function/decorators"]
            else:
                tags, errors = parse_tags(comment[0], vocabulary)
                if comment[1] != node.col_offset:
                    errors.append("audit comment must have the same indentation as its function")
                if source_lines[line - 2][:comment[1]].strip():
                    errors.append("audit comment must occupy its own line")
            for error in errors:
                diagnose(relative, line, "invalid-tags" if comment else "untagged", error)
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            stub = not body or all(
                isinstance(item, ast.Pass) or (
                    isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and item.value.value is Ellipsis
                ) for item in body
            )
            body_text = ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)
            identifier = f"{relative}:{name}" + (f"@{node.lineno}" if name_counts[name] > 1 else "")
            owner = relative.split("/")[2] if relative.startswith("inference_manager/backends/") and relative.count("/") > 2 else "core"
            if relative.startswith("inference_manager/cli/") or relative == "inference-manager":
                owner = "cli"
            functions.append({
                "id": identifier, "name": name, "symbol": node.name, "path": relative,
                "line": node.lineno, "end_line": node.end_lineno, "owner": owner,
                "signature": ast.unparse(node.args),
                "returns": ast.unparse(node.returns) if node.returns else None,
                "async": isinstance(node, ast.AsyncFunctionDef),
                "decorators": [ast.unparse(item) for item in node.decorator_list],
                "tags": tags, "valid_tags": not errors,
                "body_hash": None if stub else hashlib.sha256(body_text.encode()).hexdigest(),
                "source_hash": hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
                "calls": sorted({ast.unparse(item.func) for statement in node.body
                                 for item in local_nodes(statement)
                                 if isinstance(item, ast.Call)}),
            })
        for line in comments:
            diagnose(relative, line, "orphan-tag", "audit comment is not attached to a function")
    for function in functions:
        function["name_references"] = references[function["symbol"]]
    if not functions:
        diagnose("", 0, "empty-inventory", "no functions found in configured source paths")
    usage = {category: Counter(tag for fn in functions for tag in fn["tags"].get(category, [])) for category in CATEGORIES}
    return {
        "functions": functions, "diagnostics": diagnostics,
        "tag_usage": usage,
        "unused_tags": {key: sorted(set(vocabulary[key]) - usage[key].keys()) for key in CATEGORIES},
    }


def purpose_overlap(left: set, right: set) -> float:
    return round(len(left & right) / len(left | right), 3) if left or right else 0


def compare(left: dict, right: dict) -> dict:
    a, b = (set(fn["tags"].get("purpose", [])) for fn in (left, right))
    shared = sorted(a & b)
    return {
        "left": left["id"], "right": right["id"],
        "purpose_overlap": purpose_overlap(a, b),
        "shared_purposes": shared,
        "same_ast_body": bool(left["body_hash"] and left["body_hash"] == right["body_hash"]),
        "same_signature": (left["signature"], left["returns"], left["async"]) == (right["signature"], right["returns"], right["async"]),
        "different_effects": left["tags"].get("effects") != right["tags"].get("effects"),
        "shared_calls": sorted(set(left["calls"]) & set(right["calls"])),
        "cross_owner": left["owner"] != right["owner"],
        "shared_helper": "shared-helper" in (*left["tags"].get("role", []), *right["tags"].get("role", [])),
    }


def overlapping_pairs(functions: list[dict]):
    # ponytail: exhaustive O(n²) comparisons; filter --purpose before larger audits.
    for left, right in itertools.combinations(functions, 2):
        pair = compare(left, right)
        if pair["purpose_overlap"] or pair["same_ast_body"]:
            yield pair


def priority(pair: dict) -> tuple:
    return (pair["same_ast_body"], pair["cross_owner"] and pair["shared_helper"],
            pair["cross_owner"], len(pair["shared_calls"]), pair["purpose_overlap"])


def inventory_changes(previous: dict, current: dict) -> dict:
    before, after = ({fn["id"]: fn for fn in inventory["functions"]} for inventory in (previous, current))
    return {
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "changed": sorted(key for key in before.keys() & after.keys()
                          if (before[key]["source_hash"], before[key]["tags"])
                          != (after[key]["source_hash"], after[key]["tags"])),
    }


def report(inventory: dict, functions: list[dict], pairs: list[dict]) -> str:
    total = len(inventory["functions"])
    valid = sum(fn["valid_tags"] for fn in inventory["functions"])
    lines = ["# Function audit", "", f"Tag coverage: **{valid}/{total}**. Diagnostics: **{len(inventory['diagnostics'])}**.",
             f"Compared **{len(functions) * (len(functions) - 1) // 2}** unordered pairs; **{len(pairs)}** have shared purpose tags or identical AST bodies.", "",
             "Overlap identifies review candidates, not behavioral equivalence. Identical AST bodies can still resolve names differently. No code is declared dead or changed.", "",
             "## Review first", "", "| Function A | Function B | Signals |", "| --- | --- | --- |"]
    for pair in sorted(pairs, key=priority, reverse=True)[:20]:
        signals = [*pair["shared_purposes"]]
        if pair["same_ast_body"]:
            signals.append("same AST body")
        if pair["shared_helper"]:
            signals.append("existing shared helper")
        if pair["different_effects"]:
            signals.append("different effects")
        if not pair["same_signature"]:
            signals.append("different signatures")
        lines.append(f"| `{pair['left']}` | `{pair['right']}` | {', '.join(signals)} |")
    lines += ["", "## Reference review", "", "These internal functions have no syntactic name references in the selected source. Check dynamic calls, external APIs and registrations before considering deletion. Name matches are not resolved callers; tests are outside the default scope.", ""]
    lines.extend(f"- `{fn['id']}`" for fn in functions if not fn["name_references"]
                 and fn["tags"].get("role") == ["internal"] and not fn["symbol"].startswith("__"))
    lines += ["", "## Functions with several responsibilities", ""]
    lines.extend(f"- `{fn['id']}`: {', '.join(fn['tags']['purpose'])}" for fn in functions if len(fn["tags"].get("purpose", [])) >= 3)
    lines += ["", "## Diagnostics", ""]
    lines.extend(f"- {item['path']}:{item['line']} [{item['code']}]: {item['message']}" for item in inventory["diagnostics"])
    lines += ["", "## Unused vocabulary", ""]
    lines.extend(f"- {key}: {', '.join(values) or 'none'}" for key, values in inventory["unused_tags"].items())
    if "changes" in inventory:
        lines += ["", "## Changes since previous inventory", "", "Source or tag changes need their comparisons reviewed again; unchanged line numbers are not required.", ""]
        lines.extend(f"- {kind}: `{name}`" for kind, names in inventory["changes"].items() for name in names)
    lines += ["", "## Deduplication decisions", "",
              "For each candidate, record input/default and output contracts, state ownership, side effects, errors, timeouts, cancellation, and dynamic callers. Choose reuse, merge shared portion, keep distinct, delete with reachability evidence, or unresolved. Name the surviving module and meaningful checks. Prefer an existing shared helper; introduce a new abstraction only after identifying multiple concrete users.", ""]
    return "\n".join(lines)


def write_outputs(directory: Path, inventory: dict, functions: list[dict], pairs: list[dict], markdown: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "functions.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    (directory / "report.md").write_text(markdown, encoding="utf-8")
    fields = list(compare(functions[0], functions[0])) if functions else ["left", "right", "purpose_overlap"]
    with (directory / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value for key, value in pair.items()} for pair in pairs)
    with (directory / "matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["function", *(fn["id"] for fn in functions)])
        purposes = [set(fn["tags"].get("purpose", [])) for fn in functions]
        for function, left in zip(functions, purposes):
            writer.writerow([function["id"], *(purpose_overlap(left, right) for right in purposes)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tags", type=Path, default=Path("tools/audit_tags.toml"), help="vocabulary file, relative to --root")
    parser.add_argument("--purpose", help="restrict comparisons to one declared purpose; validation still covers all source")
    parser.add_argument("--previous", type=Path, help="previous functions.json to detect added, removed or changed functions/tags")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate coverage and tags without pair comparisons")
    mode.add_argument("--output", type=Path, help="write functions.json, pairs.csv, matrix.csv and report.md")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        vocabulary = load_vocabulary(root / args.tags)
        if args.purpose and args.purpose not in vocabulary["purpose"]:
            raise ValueError(f"unknown purpose: {args.purpose}")
        inventory = scan(root, vocabulary)
        if args.previous:
            inventory["changes"] = inventory_changes(json.loads(args.previous.read_text(encoding="utf-8")), inventory)
        if args.check:
            for item in inventory["diagnostics"]:
                print(f"{item['path']}:{item['line']}: {item['message']}")
            valid = sum(fn["valid_tags"] for fn in inventory["functions"])
            print(f"{valid}/{len(inventory['functions'])} functions tagged; {len(inventory['diagnostics'])} diagnostics")
        else:
            functions = [fn for fn in inventory["functions"] if not args.purpose or args.purpose in fn["tags"].get("purpose", [])]
            pairs = list(overlapping_pairs(functions))
            markdown = report(inventory, functions, pairs)
            if args.output:
                write_outputs(args.output, inventory, functions, pairs, markdown)
                print(f"Wrote {len(functions)} functions and {len(pairs)} overlapping pairs to {args.output}")
            else:
                print(markdown, end="")
        return int(bool(inventory["diagnostics"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"audit: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
