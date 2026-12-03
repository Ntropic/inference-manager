"""FlashInfer #5176: mask padded FA2 graph CTAs even without split-KV.

Backport to the 0.7.0.post1 wheel, including its separate paged consumer header.
https://github.com/flashinfer-ai/flashinfer/pull/5176
"""
import hashlib
import logging
from pathlib import Path
import re
import shutil
import tempfile

TARGET_PACKAGES = {'vllm': '0.32.0', 'flashinfer-python': '0.7.0.post1'}
PATCH_VERSION = '2'


# audit: purpose=patch.transform; effects=pure; role=internal
def scheduler(source):
    start = source.index('    plan_info.block_valid_mask_offset', source.index('"batch_prefill_merge_indptr"'))
    end = source.index('\n  float_workspace_size_out', start)
    old = source[start:end]
    if old.count('std::copy(merge_indptr_vec') != 1 or old.count('block_valid_mask_h[i]') != 1:
        raise RuntimeError('FlashInfer #5176: unsupported scheduler source')
    new = '''
    if constexpr (MATERIALIZE) {
      IdType* merge_indptr_h =
          GetPtrFromBaseOffset<IdType>(page_locked_int_buffer, plan_info.merge_indptr_offset);
      std::copy(merge_indptr_vec.begin(), merge_indptr_vec.end(), merge_indptr_h);
    } else {
      (void)merge_indptr_vec;
    }
  }
  if (enable_cuda_graph) {
    plan_info.block_valid_mask_offset = int_allocator.aligned_alloc_offset(
        sizeof(bool) * padded_batch_size, 16, "batch_prefill_block_valid_mask");
    if constexpr (MATERIALIZE) {
      bool* block_valid_mask_h =
          GetPtrFromBaseOffset<bool>(page_locked_int_buffer, plan_info.block_valid_mask_offset);
      for (uint32_t i = 0; i < padded_batch_size; ++i) {
        block_valid_mask_h[i] = i < new_batch_size;
      }
    }
  }
'''
    return source[:start] + new + source[end:]


# audit: purpose=patch.transform; effects=pure; role=internal
def consumer(source, expected):
    pattern = (r'(?P<indent> +)if \((?P<plan>plan_info(?:_[pd])?)\.enable_cuda_graph\) \{\n'
               r' +params\.block_valid_mask =\n'
               r' +GetPtrFromBaseOffset<bool>\((?P<buffer>int_buffer_ptr(?:_[pd])?), '
               r'(?P=plan)\.block_valid_mask_offset\);\n +\}\n')
    matches = list(re.finditer(pattern, source))
    if len(matches) != expected:
        raise RuntimeError('FlashInfer #5176: unsupported consumer source')
    for match in reversed(matches):
        plan, buffer = match['plan'], match['buffer']
        tail = source[match.end():]
        anchor = f'if ({plan}.enable_cuda_graph) {{\n'
        if anchor not in tail:
            raise RuntimeError('FlashInfer #5176: graph consumer missing')
        indent = match['indent'][:-2]
        tail = tail.replace(anchor, anchor + indent + '  params.block_valid_mask =\n'
                            + indent + f'      GetPtrFromBaseOffset<bool>({buffer}, {plan}.block_valid_mask_offset);\n', 1)
        source = source[:match.start()] + tail
    return source


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    from flashinfer.jit import core, env
    if getattr(core, '_im_pr5176', False):
        return
    header = Path('flashinfer/attention/scheduler.cuh')
    edits = {name: consumer((env.FLASHINFER_CSRC_DIR / name).read_text(), count)
             for name, count in [('batch_prefill.cu', 1), ('batch_prefill_paged.cuh', 1),
                                 ('pod.cu', 1), ('batch_pod.cu', 2)]}
    fixed_header = scheduler((env.FLASHINFER_INCLUDE_DIR / header).read_text())
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(str(env.FLASHINFER_JIT_DIR).encode())
    digest.update(fixed_header.encode())
    for content in edits.values():
        digest.update(content.encode())
    workspace = env.FLASHINFER_JIT_DIR.parent / ('pr5176-' + digest.hexdigest()[:16])
    workspace.mkdir(parents=True, exist_ok=True)
    # Publish the complete include tree atomically; quoted relative includes must
    # not fall back to an unpatched scheduler in the installed tree.
    tree = workspace / 'sources'
    with tempfile.TemporaryDirectory(dir=workspace) as temporary:
        stage = Path(temporary) / 'sources'
        shutil.copytree(env.FLASHINFER_INCLUDE_DIR, stage / 'include')
        (stage / 'include' / header).write_text(fixed_header)
        # 0.7 copies host sources and the paged header into generated directories
        # before write_ninja. Redirect their source tree, not only ninja inputs.
        shutil.copytree(env.FLASHINFER_CSRC_DIR, stage / 'csrc')
        for name, content in edits.items():
            (stage / 'csrc' / name).write_text(content)
        try:
            stage.rename(tree)
        except OSError:
            if not tree.is_dir():
                raise
    env.FLASHINFER_CSRC_DIR = tree / 'csrc'
    env.FLASHINFER_INCLUDE_DIR = tree / 'include'
    env.FLASHINFER_JIT_DIR = workspace / 'cached_ops'
    env.FLASHINFER_GEN_SRC_DIR = workspace / 'generated'
    env.FLASHINFER_AOT_DIR = workspace / 'no_aot'
    core._im_pr5176 = True
    logging.getLogger(__name__).warning('FlashInfer PR #5176 installed; isolated JIT: %s', workspace)
