#!/usr/bin/env python3
"""Reject an attention module unless it is explicitly native and emits FP4 MMA."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


NATIVE_SASS = "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3"
BF16_MMA = re.compile(r"(?:[A-Z]*MMA)[^\n]*BF16")


def sass_functions(text: str) -> dict[str, str]:
    functions: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        marker = "Function : "
        if marker in line:
            name = line.split(marker, 1)[1].strip()
            current = functions.setdefault(name, [])
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines) for name, lines in functions.items()}


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} MODULE.so")
    module = Path(sys.argv[1]).resolve()
    if not module.is_file():
        raise SystemExit(f"module does not exist: {module}")

    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    if manifest.get("selectable") is not True:
        raise SystemExit("native module is not selectable")
    if manifest.get("native_fp4_mma") is not True:
        raise SystemExit("manifest does not attest native FP4 MMA")
    hot_kernels = manifest.get("hot_kernels")
    if not isinstance(hot_kernels, dict) or set(hot_kernels) != {"prefill", "decode"} or any(
        not isinstance(name, str) or not name for name in hot_kernels.values()
    ):
        raise SystemExit("manifest must identify prefill and decode hot-kernel name substrings")

    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None and Path("/opt/cuda/bin/cuobjdump").is_file():
        cuobjdump = "/opt/cuda/bin/cuobjdump"
    if cuobjdump is None:
        raise SystemExit("cuobjdump is unavailable")
    result = subprocess.run(
        [cuobjdump, "--dump-sass", str(module)],
        check=True,
        capture_output=True,
        text=True,
    )
    functions = sass_functions(result.stdout)
    total = 0
    for phase in ("prefill", "decode"):
        substring = hot_kernels[phase]
        matches = [(name, body) for name, body in functions.items() if substring in name]
        if len(matches) != 1:
            raise SystemExit(
                f"{phase} hot-kernel selector {substring!r} matched {len(matches)} functions"
            )
        name, body = matches[0]
        count = body.count(NATIVE_SASS)
        if count == 0:
            raise SystemExit(f"{phase} hot kernel does not emit native FP4 MMA: {name}")
        if BF16_MMA.search(body):
            raise SystemExit(f"{phase} hot kernel contains BF16 MMA: {name}")
        total += count
    print(f"native SM120 FP4 MMA verified in prefill and decode: {total} instruction(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
