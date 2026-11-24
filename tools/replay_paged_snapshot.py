"""Replay one locally trusted paged_run snapshot, optionally under Compute Sanitizer."""
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    args = parser.parse_args()
    import torch
    from flashinfer.prefill import get_batch_prefill_module
    path = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches/diagnostics/prefill_boundaries/patch_prefill_boundaries.py'
    spec = importlib.util.spec_from_file_location('snapshot_helper', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    snapshot = torch.load(args.snapshot, map_location='cpu', weights_only=True)
    assert snapshot['format'] == 1 and snapshot['bytes'] <= 2 * 1024**3
    module = get_batch_prefill_module(*snapshot['factory'])
    restored = helper.restore_arguments(snapshot)
    torch.cuda.synchronize()
    print(json.dumps({'event': 'replay', 'bytes': snapshot['bytes'],
                      'context': snapshot['context'], 'original_error': snapshot['error']}), flush=True)
    module.paged_run(*restored)
    torch.cuda.synchronize()
    print(json.dumps({'event': 'complete', 'output_finite': bool(torch.isfinite(restored[10]).all())}), flush=True)


if __name__ == '__main__':
    main()
