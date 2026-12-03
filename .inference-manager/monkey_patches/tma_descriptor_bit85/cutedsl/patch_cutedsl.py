"""Opt-in CuTe DSL host descriptor guard, using NVIDIA's Blackwell workaround.

The 4.8.0 runtime exports _cuTensorMapEncodeTiled with the CUDA driver ABI.
Its own bit85 guard is gated on driver <=13010. Redirect just that JIT symbol
to a forwarding helper, then apply the group's contiguous-prefix guard.
No CUDA driver/library binaries or installed package sources are modified.
"""
import functools
import hashlib
from importlib.metadata import distribution, version
import logging
import os
from pathlib import Path
import subprocess
import tempfile

from .._common import blackwell

TARGET_PACKAGES = {
    'vllm': '0.34.0rc1.dev1205+g8d5e012ab',
    'nvidia-cutlass-dsl': '4.8.0',
    'nvidia-cutlass-dsl-libs-cu13': '4.8.0',
}
PATCH_VERSION = '3'
OLD_SYMBOL = '_cuTensorMapEncodeTiled'
NEW_SYMBOL = 'im_cutedsl_encode_tiled_bit85'
SIGNATURE = '!llvm.func<i32 (ptr, i32, i32, ptr, ptr, ptr, ptr, ptr, i32, i32, i32, i32)>'


# audit: purpose=patch.transform; effects=unknown; role=internal
def _inline_tma_ops(module_text):
    """Count CuTe IR descriptor operations; never edits their opaque fields."""
    return sum(module_text.count(name) for name in (
        'atom_make_non_exec_tiled_tma_load',
        'atom_make_non_exec_tiled_tma_store',
        'nvgpu.tma.create.descriptor',
    ))


# audit: purpose=patch.transform; effects=state; role=internal
def redirect(module):
    """Change the known host-call symbol only, never opaque descriptor bytes/IR."""
    from cutlass._mlir import ir
    with module.context:
        table = ir.SymbolTable(module.operation)
        if OLD_SYMBOL not in table:
            return False
        operation = table[OLD_SYMBOL]
        if (operation.name != 'llvm.func'
                or str(operation.attributes['function_type'].value) != SIGNATURE
                or len(operation.regions[0].blocks)):
            raise RuntimeError('CuTe bit85: unsupported tensor-map helper ABI')
        if NEW_SYMBOL in table:
            raise RuntimeError('CuTe bit85: conflicting tensor-map helper symbol')
        ir.SymbolTable.replace_all_symbol_uses(OLD_SYMBOL, NEW_SYMBOL, module.operation)
        operation.attributes['sym_name'] = ir.StringAttr.get(NEW_SYMBOL)
        return True


# audit: purpose=patch.transform; effects=filesystem,process,state; role=internal
def build_helper(runtime, headers, workspace):
    """Compile a tiny CPU helper; CUDA code generation and GPU access not used."""
    directory = Path(__file__).parent
    workspace.mkdir(parents=True, exist_ok=True)
    library = workspace / 'libim_cutedsl_bit85.so'
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=workspace) as temporary:
            output = Path(temporary) / library.name
            subprocess.run([
                'cc', '-std=c11', '-shared', '-fPIC', '-O2', '-Wall', '-Werror',
                '-I', str(headers), '-I', str(directory.parent),
                str(directory / 'encode.c'), str(runtime),
                '-Wl,-z,defs', f'-Wl,-rpath,{runtime.parent}', '-o', str(output),
            ], check=True, capture_output=True, text=True)
            os.replace(output, library)
    return library


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    if os.environ.get('INFERENCE_MANAGER_B12X_TMA_BIT85') != '1':
        return
    if not blackwell():
        raise RuntimeError('CuTe bit85 diagnostic requires Blackwell SM100/SM120')
    if any(version(name) != '4.8.0' for name in
           ('nvidia-cutlass-dsl', 'nvidia-cutlass-dsl-libs-cu13')):
        raise RuntimeError('CuTe bit85: only CuTe DSL 4.8.0 CUDA13 is reviewed')
    from cutlass.base_dsl.compiler import Compiler
    if getattr(Compiler, '_im_tma_bit85', False):
        return
    from cutlass.base_dsl.dsl import DSLSingletonMeta
    # Importing cutlass itself creates the two DSL singletons, before any JIT.
    # Their captured environment must be updated too; live compiled functions
    # cannot be redirected, so refuse installation once either cache is used.
    instances = list(DSLSingletonMeta._instances.values())
    if any(len(dsl.jit_cache) for dsl in instances):
        raise RuntimeError('CuTe bit85 must load before any DSL JIT compilation')
    from cutlass.base_dsl.env_manager import get_prefix_dsl_libs, get_str_env_var
    support = get_prefix_dsl_libs('CUTE_DSL')
    if not support:
        raise RuntimeError('CuTe bit85: CUDA13 DSL runtime not found')
    runtime = Path(distribution('nvidia-cutlass-dsl-libs-cu13').locate_file(
        'nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so')).resolve()
    if str(runtime) not in [str(Path(p).resolve()) for p in support.split(os.pathsep)]:
        raise RuntimeError('CuTe bit85: selected runtime is not reviewed CUDA13 library')
    site = Path(distribution('nvidia-cutlass-dsl').locate_file(''))
    headers = site / 'nvidia/cu13/include'
    if not (headers / 'cuda.h').is_file():
        raise RuntimeError('CuTe bit85: CUDA13 toolkit headers are missing')
    root = Path(__file__).parent
    digest = hashlib.sha256(str(runtime).encode())
    for path in (Path(__file__), root / 'encode.c', root.parent / 'tma_bit85.h'):
        digest.update(path.read_bytes())
    workspace = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / (
        'inference-manager/cutedsl-bit85-' + digest.hexdigest()[:16])
    library = build_helper(runtime, headers, workspace)
    libraries = support + os.pathsep + str(library)
    # Do not contaminate normal caches with references to the opt-in helper.
    cache_dir = str(workspace / 'jit')
    for prefix in {'CUTE_DSL', *(dsl.name for dsl in instances)}:
        os.environ[prefix + '_LIBS'] = libraries
        os.environ[prefix + '_CACHE_DIR'] = cache_dir
    # TVM's BinaryExecutionEngine re-reads this getter instead of the singleton
    # fields. Its lru_cache otherwise retains the pre-patch library/cache paths.
    get_str_env_var.cache_clear()
    for dsl in instances:
        dsl.envar.shared_libs = libraries
        dsl.envar.cache_dir = cache_dir
    original = Compiler.jit
    coverage = os.environ.get('INFERENCE_MANAGER_TMA_COVERAGE') == '1'
    counts = {'modules': 0, 'redirected': 0, 'inline_ops': 0}

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @functools.wraps(original)
    def jit(self, module, opt_level=2, shared_libs=()):
        redirected = redirect(module)
        if coverage:
            inline_ops = _inline_tma_ops(str(module))
            counts['modules'] += 1
            counts['redirected'] += int(redirected)
            counts['inline_ops'] += inline_ops
            n = counts['modules']
            if n <= 1048576 and n & (n - 1) == 0:
                logging.getLogger(__name__).warning(
                    'TMA coverage: JIT modules=%d redirected=%d inline_ops=%d; '
                    'inline ops are observed, not bit85-protected',
                    n, counts['redirected'], counts['inline_ops'])
        return original(self, module, opt_level, [*shared_libs, str(library)])

    Compiler.jit = jit
    Compiler._im_tma_bit85 = True
    logging.getLogger(__name__).warning(
        'CuTe bit85: enabled CUDA13 tiled-descriptor layout guard; isolated cache %s',
        workspace)
