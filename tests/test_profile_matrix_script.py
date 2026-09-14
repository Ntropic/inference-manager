"""Run directly with Python; no server or GPU is used."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def test_profile_matrix_script():
    script = Path(__file__).resolve().parents[1] / ".inference-manager/backends/vllm/profile-matrix.sh"
    models = {
        "qwen3.8:27b",
        "qwen3.8:27b-pruned",
        "qwen3.8:27b-quasar",
        "qwen3.8:27b-quasar-pruned",
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        log = root / "calls.jsonl"
        mock = root / "mock control"
        mock.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['CALL_LOG'], 'a') as log:\n"
            "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "sys.exit(int(os.environ['FAIL_CODE']) "
            "if os.environ['FAIL_MODEL'] in (sys.argv[2], '*') else 0)\n"
        )
        mock.chmod(0o755)
        output = root / "results with spaces"
        for fail_model, fail_code in (
            ("", 0),
            ("qwen3.8:27b", 7),
            ("qwen3.8:27b-quasar-pruned@mtp3", 7),
            ("qwen3.8:27b-quasar-pruned@dflash2", 7),
            ("*", 7),
            ("*", 130),
        ):
            log.write_text("")
            result = subprocess.run(
                [str(script), str(output)],
                env={
                    **os.environ,
                    "INFERENCE_MANAGER_BIN": str(mock),
                    "CALL_LOG": str(log),
                    "FAIL_MODEL": fail_model,
                    "FAIL_CODE": str(fail_code),
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            if fail_code == 130:
                assert result.returncode == 130, result.stderr
                assert len(calls) == 1  # Cancellation must not start another profile.
                continue
            assert result.returncode == bool(fail_model), result.stderr
            assert len(calls) == 24  # Ordinary failures must not truncate the sweep.
            coverage = set()
            outputs = set()
            for call in calls:
                assert call[0] == "profile"
                options = {}
                for arg in call[2:]:
                    if arg.startswith("--"):
                        assert arg not in options
                        key = arg
                        options[key] = []
                    else:
                        options[key].append(arg)
                assert "--max-num-seqs" not in options
                destination = options["--output"][0]
                assert Path(destination).is_relative_to(output)
                assert destination not in outputs
                outputs.add(destination)
                workload = Path(destination).parent.name
                concurrency = options["--concurrent"]
                if workload == "speed":
                    assert options["--pp"] == ["2048"]
                    assert options["--tg"] == ["128"]
                    assert options["--runs"] == ["8"]
                    assert concurrency == ["1", "4", "8", "16"]
                    assert options["--gpu-memory-utilization"] == ["0.90"]
                    assert options["--measure"] == [
                        "kv-gib", "kv-tokens", "gpu-gib", "acceptance"
                    ]
                else:
                    assert workload == "capacity"
                    assert "--pp" not in options and "--tg" not in options
                    assert concurrency == ["4"]
                    assert options["--gpu-memory-utilization"] == ["0.90", "0.925", "0.95"]
                    assert options["--stop-on-failure"] == ["gpu-memory-utilization"]
                    assert options["--measure"] == ["kv-gib", "kv-tokens", "gpu-gib"]
                for depth in options.get(
                    "--speculative-config.num_speculative_tokens", ["0"]
                ):
                    for count in concurrency:
                        cell = (call[1], int(depth), workload, int(count))
                        assert cell not in coverage
                        coverage.add(cell)
            expected = {
                (model + variant, depth, workload, count)
                for model in models
                for variant, depths in (
                    ("", [0]), ("@mtp3", range(1, 6)), ("@dflash2", range(4, 11))
                )
                for depth in depths
                for workload, counts in (("speed", (1, 4, 8, 16)), ("capacity", (4,)))
                for count in counts
            }
            assert coverage == expected


if __name__ == "__main__":
    test_profile_matrix_script()
    print("Profile matrix script checks passed")
