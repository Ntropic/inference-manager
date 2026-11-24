"""Bounded synthetic FA2 NVFP4 attention test; no model or manager required.

Run with the installed vLLM runtime's Python. This tests the upstream kernel
with vLLM's packed cache layout and optional real cache writer, not the exact failed request.
Use --check-numerics --shuffle-pages --context 257 --query-tokens 17 --iterations 1
for a small writer/layout/attention check with a planted corruption control.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def model_writer(cache, split_cache, patch_root):
    """Load the selected file's real writer adapter, without loading a model."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from inference_manager.monkey_patches import load_module
    import torch

    root = Path(patch_root).resolve()
    path = root / 'sm120/vllm_pr_59791/patch_vllm_pr_59791.py'
    patch = load_module(path, root)

    class WriterProbe:
        is_kvcache_nvfp4 = True
        nvfp4_trtllm_gen = False
        cache_dtype = "nvfp4"
        kv_sharing_target_layer_name = None
        num_kv_heads = 4

        def do_kv_cache_update(self, *args):
            raise AssertionError('test unexpectedly reached the unpatched writer')

    patch._patch_writer(SimpleNamespace(
        FlashInferImpl=WriterProbe, nvfp4_split_data_scale=split_cache))
    patch._load_writer()
    impl = WriterProbe()
    layer = SimpleNamespace(
        _k_scale=torch.tensor(0.75, dtype=torch.float32, device='cuda'),
        _v_scale=torch.tensor(1.25, dtype=torch.float32, device='cuda'))
    print(json.dumps({'writer_patch': str(path),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'k_global_scale': 0.75, 'v_global_scale': 1.25}), flush=True)
    return lambda keys, values, slots: impl.do_kv_cache_update(
        layer, keys, values, cache, slots)


def check_written_side(data, scales, source, global_scale, page_indices, page_size):
    """Independently decode FP4 nibbles and check each 16-value block's scale."""
    import torch

    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=source.device)
    lut = torch.cat((levels, -levels))
    boundaries = (levels[:-1] + levels[1:]) / 2
    decoded = torch.empty_like(source, dtype=torch.float32)
    for start in range(0, source.shape[0], 2048):
        positions = torch.arange(start, min(start + 2048, source.shape[0]), device=source.device)
        physical = page_indices[positions // page_size].long()
        offsets = positions % page_size
        packed = data[physical, :, offsets, :]
        scale_bytes = scales.view(torch.uint8)[physical, :, offsets, :]
        sf = scale_bytes.view(torch.float8_e4m3fn).float()
        original = source[start:start + positions.numel()].float().reshape(-1, 4, 16, 16)
        expected_sf = (original.abs().amax(-1) / (6 * global_scale)).to(torch.float8_e4m3fn)
        torch.testing.assert_close(scale_bytes, expected_sf.view(torch.uint8), rtol=0, atol=0)
        values = torch.stack((lut[(packed & 15).long()], lut[(packed >> 4).long()]), -1)
        actual = values.reshape(-1, 4, 16, 16) * sf.unsqueeze(-1) * global_scale
        # Check nearest FP4 reconstruction, allowing either answer at exact ties.
        unit = sf.unsqueeze(-1) * global_scale
        normalized = original.abs() / unit
        nearest = levels[torch.bucketize(normalized.contiguous(), boundaries)] * unit
        best_error = (nearest - original.abs()).abs()
        excess = (actual - original).abs() - best_error
        if not torch.isfinite(actual).all() or (excess > 5e-5 * unit.clamp_min(1)).any():
            raise AssertionError(f'writer data mismatch at tokens {start}:{start + positions.numel()}')
        decoded[start:start + positions.numel()] = actual.reshape(-1, 4, 256)
    return decoded


def dense_reference(q, keys, values):
    """FP32 causal GQA reference; bound scores to 32 queries and one KV head."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    output = torch.empty_like(q, dtype=torch.float32)
    key_positions = torch.arange(keys.shape[0], device=q.device)
    for start in range(0, q.shape[0], 32):
        end = min(start + 32, q.shape[0])
        query_positions = keys.shape[0] - q.shape[0] + torch.arange(start, end, device=q.device)
        mask = key_positions[None, None, :] > query_positions[:, None, None]
        for head in range(4):
            queries = q[start:end, head * 6:(head + 1) * 6].float()
            scores = torch.einsum('qhd,td->qht', queries, keys[:, head]) / 16
            scores.masked_fill_(mask, -torch.inf)
            output[start:end, head * 6:(head + 1) * 6] = torch.einsum(
                'qht,td->qhd', scores.softmax(-1), values[:, head])
    return output


def check_attention(output, expected):
    import torch

    error = torch.linalg.vector_norm(output.float() - expected) / torch.linalg.vector_norm(expected)
    print(json.dumps({'attention_relative_l2': error.item(),
                      'attention_max_abs': (output.float() - expected).abs().max().item()}), flush=True)
    if not torch.isfinite(error) or error > 0.02:
        raise AssertionError('FA2 differs from independent dequantized-cache attention by >2% relative L2')
    torch.testing.assert_close(output.float(), expected, atol=0.01, rtol=0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=int, default=45056)
    parser.add_argument('--query-tokens', type=int, default=2048)
    parser.add_argument('--page-size', type=int, default=16,
                        help='cache page tokens, including hybrid-model storage pages (multiple of 16)')
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--writer', action='store_true', help='write BF16 K/V in chunks using the model-path NVFP4 writer')
    parser.add_argument('--shuffle-pages', action='store_true', help='permute physical pages, leaving unused pages')
    parser.add_argument('--check-numerics', action='store_true',
                        help='test the actual writer adapter, variable K/V, global scales and independent causal attention')
    parser.add_argument('--check-xqa', action='store_true',
                        help='also check single-token XQA decode against the same independent reference (requires --check-numerics)')
    parser.add_argument('--patch-root', default=str(Path.home() / '.inference-manager/monkey_patches'),
                        help='patch root used by --check-numerics (default: installed home patches)')
    args = parser.parse_args()
    if args.check_xqa and not args.check_numerics:
        parser.error('--check-xqa requires --check-numerics')
    if not 1 <= args.query_tokens <= args.context <= 262144:
        parser.error('require 1 <= query-tokens <= context <= 262144')
    if not 16 <= args.page_size <= 262144 or args.page_size % 16:
        parser.error('page-size must be a multiple of 16 between 16 and 262144')
    if not 1 <= args.iterations <= 10000:
        parser.error('iterations must be between 1 and 10000')

    import torch
    import flashinfer
    from vllm.utils.torch_utils import nvfp4_split_data_scale

    torch.manual_seed(args.seed)
    pages = (args.context + args.page_size - 1) // args.page_size
    # Four K and four V heads, packed 128 data bytes + 16 scale bytes/head.
    physical_pages = pages + 7 if args.shuffle_pages else pages
    cache = torch.zeros((physical_pages, 8, args.page_size, 144), dtype=torch.uint8, device='cuda')
    page_indices = (torch.randperm(physical_pages, device='cuda')[:pages] if args.shuffle_pages
                    else torch.arange(pages, device='cuda')).to(torch.int32)
    k, ks = nvfp4_split_data_scale(cache[:, :4])
    v, vs = nvfp4_split_data_scale(cache[:, 4:])
    q = torch.randn((args.query_tokens, 24, 256), dtype=torch.bfloat16, device='cuda')
    expected = torch.ones_like(q)
    run_scales = {}
    if args.check_numerics:
        write_cache = model_writer(cache, nvfp4_split_data_scale, args.patch_root)
        positions = torch.arange(args.context, device='cuda')
        # Vary amplitudes between tokens, heads, pages and 16-value scale blocks.
        amplitude = (0.5 + (positions % 7).float() / 4).view(-1, 1, 1)
        amplitude = amplitude * (0.75 + torch.arange(4, device='cuda') / 3).view(1, 4, 1)
        amplitude = amplitude * (0.5 + (torch.arange(256, device='cuda') // 16 % 5) / 3).view(1, 1, 256)
        keys = (torch.randn((args.context, 4, 256), device='cuda') * amplitude * 0.35).to(torch.bfloat16)
        values = (torch.randn_like(keys.float()) * amplitude).to(torch.bfloat16)
        slots = page_indices[positions // args.page_size].long() * args.page_size + positions % args.page_size
        reused = min(args.page_size, args.context)
        write_cache(-keys[:reused], -values[:reused], slots[:reused])
        for start in range(0, args.context, 2048):
            end = min(start + 2048, args.context)
            padding = torch.full((2, 4, 256), 777, dtype=torch.bfloat16, device='cuda')
            # One negative slot and one additional input row must both be ignored.
            write_cache(torch.cat((keys[start:end], padding)), torch.cat((values[start:end], padding)),
                        torch.cat((slots[start:end], slots.new_tensor([-1]))))
        torch.cuda.synchronize()
        decoded_k = check_written_side(k, ks, keys, 0.75, page_indices, args.page_size)
        decoded_v = check_written_side(v, vs, values, 1.25, page_indices, args.page_size)
        unused = torch.ones(physical_pages, dtype=torch.bool, device='cuda')
        unused[page_indices.long()] = False
        assert not cache[unused].any(), 'writer modified unused physical pages'
        tail = args.context % args.page_size
        if tail:
            for part in (k, v, ks.view(torch.uint8), vs.view(torch.uint8)):
                assert not part[page_indices[-1].long(), :, tail:].any(), 'writer modified partial-page padding'
        print('PASS writer: scales, FP4 reconstruction, reused page, negative/padded slots', flush=True)
        # A planted token-scale permutation must be rejected; restore before FA2.
        original_scales = vs.view(torch.uint8).clone()
        vs.view(torch.uint8).copy_(original_scales.roll(1, dims=2))
        try:
            check_written_side(v, vs, values, 1.25, page_indices, args.page_size)
        except AssertionError:
            print('PASS negative control: V-scale permutation detected', flush=True)
        else:
            raise AssertionError('test failed to detect planted V-scale corruption')
        finally:
            vs.view(torch.uint8).copy_(original_scales)
        del original_scales, amplitude, keys, values
        print('computing bounded FP32 causal attention reference', flush=True)
        expected = dense_reference(q, decoded_k, decoded_v)
        del decoded_k, decoded_v
        run_scales = {'q_scale': None, 'k_scale': 0.75, 'v_scale': 1.25}
    else:
        k.copy_(torch.randint(0, 256, k.shape, dtype=torch.uint8, device='cuda'))
        v.fill_(0x22)  # Both FP4 nibbles are 1; expected attention output is 1.
        ks.view(torch.uint8).fill_(0x38)  # E4M3 scale 1.
        vs.view(torch.uint8).fill_(0x38)
    if args.writer and not args.check_numerics:
        from flashinfer.page import _nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_kernel as write_cache
        from flashinfer.utils import TensorLayout

        scale = torch.ones((), dtype=torch.float32, device='cuda')
        head_values = torch.tensor([6, 12, 18, 24], dtype=torch.bfloat16, device='cuda')
        expected = head_values.repeat_interleave(6).view(1, 24, 1).expand_as(q)
        print('writing cache in chunks with physical slot mapping', flush=True)
        for start in range(0, args.context, args.query_tokens):
            positions = torch.arange(start, min(start + args.query_tokens, args.context), device='cuda')
            slots = page_indices[positions // args.page_size].long() * args.page_size + positions % args.page_size
            keys = torch.randn((positions.numel(), 4, 256), dtype=torch.bfloat16, device='cuda')
            values = head_values.view(1, 4, 1).expand_as(keys).contiguous()
            write_cache(keys, values, slots, k, v, ks, vs, scale, scale, TensorLayout.HND.value)
        torch.cuda.synchronize()
        print('cache write complete', flush=True)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device='cuda')
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, 'HND', backend='fa2')
    def index(values):
        return torch.tensor(values, dtype=torch.int32, device='cuda')
    wrapper.plan(
        index([0, args.query_tokens]), index([0, pages]),
        page_indices,
        index([(args.context - 1) % args.page_size + 1]),
        24, 4, 256, args.page_size, causal=True,
        q_data_type=torch.bfloat16, kv_data_type=torch.uint8,
        disable_split_kv=True,
    )
    torch.cuda.synchronize()
    print(json.dumps({'phase': 'planned', **vars(args), 'kv_stride': k.stride(),
                      'scale_stride': ks.stride(), 'torch': torch.__version__,
                      'flashinfer': flashinfer.__version__, 'gpu': torch.cuda.get_device_name()}), flush=True)
    for iteration in range(args.iterations):
        start = time.monotonic()
        print(f'launch {iteration + 1}/{args.iterations}', flush=True)
        output = wrapper.run(q, (k, v), kv_cache_sf=(ks, vs), **run_scales)
        torch.cuda.synchronize()
        if args.check_numerics:
            check_attention(output, expected)
        else:
            torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
        print(f'PASS {iteration + 1}: {time.monotonic() - start:.3f}s', flush=True)

    if args.check_xqa:
        from flashinfer.decode import xqa_batch_decode_with_kv_cache

        workspace.zero_()
        decoded = xqa_batch_decode_with_kv_cache(
            query=q[-1:], kv_cache=(k, v), kv_cache_sf=(ks, vs),
            workspace_buffer=workspace, block_tables=page_indices.unsqueeze(0),
            seq_lens=index([args.context]), max_seq_len=args.context,
            bmm1_scale=0.75 / 16, bmm2_scale=1.25, kv_layout='HND',
        )
        torch.cuda.synchronize()
        check_attention(decoded, expected[-1:])
        print('PASS XQA: same native-writer cache and independent reference', flush=True)


if __name__ == '__main__':
    main()
