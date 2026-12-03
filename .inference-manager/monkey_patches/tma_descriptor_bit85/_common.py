"""Process-local JIT overlays; never modify installed libraries or old caches."""
import hashlib
import logging
import os
from pathlib import Path
import tempfile


# audit: purpose=patch.transform; effects=pure; role=internal
def blackwell():
    from vllm.platforms import current_platform
    return any(current_platform.is_device_capability_family(cc) for cc in (100, 120))


# audit: purpose=patch.transform; effects=pure; role=internal
def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('TMA bit85: unexpected source layout; refusing partial fix')
    return source.replace(old, new)


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def write_overlay(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == content:
        return
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def flashinfer_overlay():
    from flashinfer.jit import env
    if getattr(env, '_im_tma_bit85_overlay', None):
        return env._im_tma_bit85_overlay
    # Fingerprint all siblings: activating another member cannot reuse stale code.
    root = Path(__file__).parent
    digest = hashlib.sha256()
    selection = os.environ.get('INFERENCE_MANAGER_PATCHES')
    if not selection:
        raise RuntimeError('TMA bit85 overlays require manager patch selection for cache isolation')
    digest.update(selection.encode())
    for path in sorted(root.rglob('*')):
        if path.suffix in ('.py', '.h'):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    workspace = env.FLASHINFER_WORKSPACE_DIR / ('tma-bit85-' + digest.hexdigest()[:16])
    env.FLASHINFER_JIT_DIR = workspace / 'cached_ops'
    env.FLASHINFER_GEN_SRC_DIR = workspace / 'generated'
    # AOT artifacts were not built with our overlay; do not silently use them.
    env.FLASHINFER_AOT_DIR = workspace / 'no_aot'
    overlay = workspace / 'include'
    write_overlay(overlay / 'tma_bit85.h', (root / 'tma_bit85.h').read_text())
    env.CUTLASS_INCLUDE_DIRS = [overlay, *env.CUTLASS_INCLUDE_DIRS]
    env._im_tma_bit85_overlay = overlay
    logging.getLogger(__name__).info('TMA bit85: isolated FlashInfer JIT cache %s', workspace)
    return overlay
