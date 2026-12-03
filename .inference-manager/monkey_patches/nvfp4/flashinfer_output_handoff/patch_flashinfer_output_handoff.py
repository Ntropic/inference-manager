"""Local experiment: order FA2 shared-memory output stores and reads.

Not an upstream backport or a verified fix for GPU loss. Installed sources stay intact.
"""
import hashlib
import logging
from pathlib import Path
import shutil
import tempfile

TARGET_PACKAGES = {'vllm': '0.32.0', 'flashinfer-python': '0.7.0.post1'}
PATCH_VERSION = '1'


# audit: purpose=patch.transform; effects=pure; role=internal
def rewrite(source, function, end, old, new):
    start = source.index(function)
    stop = source.index(end, start)
    body = source[start:stop]
    if body.count(old) != 1:
        raise RuntimeError('FA2 output handoff: unexpected upstream source')
    return source[:start] + body.replace(old, new) + source[stop:]


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def edited_headers(include):
    mma = 'flashinfer/mma.cuh'
    prefill = 'flashinfer/attention/prefill.cuh'
    operand = ': "r"(smem_int_ptr), "r"(R[0]), "r"(R[1]), "r"(R[2]), "r"(R[3]));'
    anchor = '      uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(\n          warp_idx_x *'
    return {
        mma: rewrite((include / mma).read_text(),
                     '__device__ __forceinline__ void stmatrix_m8n8x4(', '\n#else',
                     operand, operand[:-2] + ' : "memory");'),
        prefill: rewrite((include / prefill).read_text(),
                         '__device__ __forceinline__ void write_o_reg_gmem(',
                         '\n}  // namespace', anchor,
                         '      __syncwarp();  // Publish matrix stores before cross-lane reads.\n\n' + anchor),
    }


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    from flashinfer.jit import core, env
    if getattr(core, '_im_output_handoff', False):
        return
    edits = edited_headers(env.FLASHINFER_INCLUDE_DIR)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(str(env.FLASHINFER_JIT_DIR).encode())
    for content in edits.values():
        digest.update(content.encode())
    workspace = env.FLASHINFER_JIT_DIR.parent / ('output-handoff-' + digest.hexdigest()[:16])
    workspace.mkdir(parents=True, exist_ok=True)
    tree = workspace / 'sources'
    with tempfile.TemporaryDirectory(dir=workspace) as temporary:
        stage = Path(temporary) / 'sources'
        shutil.copytree(env.FLASHINFER_INCLUDE_DIR, stage / 'include')
        shutil.copytree(env.FLASHINFER_CSRC_DIR, stage / 'csrc')
        for name, content in edits.items():
            (stage / 'include' / name).write_text(content)
        try:
            stage.rename(tree)
        except OSError:
            if not tree.is_dir():
                raise
    env.FLASHINFER_INCLUDE_DIR = tree / 'include'
    env.FLASHINFER_CSRC_DIR = tree / 'csrc'
    env.FLASHINFER_JIT_DIR = workspace / 'cached_ops'
    env.FLASHINFER_GEN_SRC_DIR = workspace / 'generated'
    env.FLASHINFER_AOT_DIR = workspace / 'no_aot'
    env.FLASHINFER_AOT_PROVIDERS = ()
    core._im_output_handoff = True
    logging.getLogger(__name__).warning('FA2 output handoff experiment enabled; isolated JIT: %s', workspace)
