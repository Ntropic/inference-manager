"""Synthetic model-sized NVFP4 down_proj test; not a failing-request reproduction."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--rows', type=int, default=2048)
    args = parser.parse_args()
    os.umask(0o077)
    toolkit = Path(sys.prefix) / 'lib/python3.12/site-packages/nvidia/cu13'
    assert (toolkit / 'bin/nvcc').is_file(), 'run with the installed vLLM runtime Python'
    os.environ['CUDA_HOME'] = os.environ['CUDA_PATH'] = str(toolkit)
    os.environ['PATH'] = str(toolkit / 'bin') + os.pathsep + os.environ['PATH']
    os.environ['LIBRARY_PATH'] = '/usr/lib' + os.pathsep + os.environ.get('LIBRARY_PATH', '')
    os.environ['MAX_JOBS'] = '4'
    compiler = Path(__file__).resolve().parents[1] / '.conda-gcc11/bin'
    for key, name in [('CC', 'gcc'), ('CXX', 'g++'), ('CUDAHOSTCXX', 'g++')]:
        os.environ[key] = str(compiler / ('x86_64-conda-linux-gnu-' + name))
    import torch
    from flashinfer import mm_fp4, nvfp4_quantize, SfLayout
    torch.manual_seed(42)
    if args.replay:
        saved = torch.load(args.snapshot, map_location='cpu', weights_only=True)
        tensors = [v.cuda() for v in saved['inputs']]
        expected = saved['output'].cuda()
    else:
        assert 0 < args.rows <= 2048
        # Actual pruned model down_proj shape: [5120, 17408].
        a = torch.randn(args.rows, 17408, device='cuda', dtype=torch.bfloat16)
        b = torch.randn(5120, 17408, device='cuda', dtype=torch.bfloat16)
        scales = [(448 * 6) / x.float().abs().amax() for x in (a, b)]
        aq, asc = nvfp4_quantize(a, scales[0], sfLayout=SfLayout.layout_128x4, do_shuffle=False)
        bq, bsc = nvfp4_quantize(b, scales[1], sfLayout=SfLayout.layout_128x4, do_shuffle=False)
        tensors = [aq, bq.T, asc, bsc.T, (1 / (scales[0] * scales[1])).reshape(1)]
        expected = mm_fp4(*tensors, out_dtype=torch.bfloat16, backend='cutlass').clone()
        torch.cuda.synchronize()
    print(json.dumps({'event': 'start', 'm': tensors[0].shape[0], 'n': tensors[1].shape[1],
                      'k': tensors[0].shape[1] * 2, 'replay': args.replay}), flush=True)
    for iteration in range(3):
        output = mm_fp4(*tensors, out_dtype=torch.bfloat16, backend='b12x')
        torch.cuda.synchronize()
        assert bool(torch.isfinite(output).all()), 'nonfinite B12x output'
        error = (torch.linalg.vector_norm(output.float() - expected.float()) /
                 torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)).item()
        print(json.dumps({'iteration': iteration, 'relative_l2_vs_cutlass': error}), flush=True)
        assert error < 0.02, 'B12x/CUTLASS disagreement exceeds 2% relative L2'
    if not args.replay:
        args.snapshot.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with args.snapshot.open('xb') as handle:
            torch.save({'inputs': [v.cpu() for v in tensors], 'output': expected.cpu()}, handle)
    print('PASS', flush=True)


if __name__ == '__main__':
    main()
