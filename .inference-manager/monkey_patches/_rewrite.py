"""Source rewriting shared by patches, including isolated runtime adapters."""

from __future__ import annotations

import inspect
import textwrap


# audit: purpose=patch.transform; effects=filesystem,unknown; role=shared-helper
def rewrite_function(function, replacements, *, name: str, unwrap: bool = False):
    """Apply (old, new[, expected_count]) edits, preserving patch composition."""
    source_function = inspect.unwrap(function) if unwrap else function
    source = getattr(function, "_inference_manager_patch_source", None)
    if source is None:
        source = textwrap.dedent(inspect.getsource(source_function))
    for replacement in replacements:
        old, new, expected = (*replacement, 1) if len(replacement) == 2 else replacement
        found = source.count(old)
        if found != expected:
            raise RuntimeError(
                f"{name} does not support this vLLM source: "
                f"expected {expected if len(replacement) == 3 else 'one'}, "
                f"found {found}: {old!r}"
            )
        source = source.replace(old, new)
    namespace = dict(source_function.__globals__)
    if source_function.__closure__:
        # Compiling a method at module scope loses its __class__ cell, which
        # zero-argument super() requires. Keep the original lexical bindings.
        closure = dict(zip(source_function.__code__.co_freevars,
                           (cell.cell_contents for cell in source_function.__closure__)))
        factory = (f'def _rewrite_with_closure({", ".join(closure)}):\n'
                   + textwrap.indent(source, '    ')
                   + f'\n    return {function.__name__}\n')
        exec(factory, namespace)
        rewritten = namespace['_rewrite_with_closure'](**closure)
    else:
        exec(source, namespace)
        rewritten = namespace[function.__name__]
    rewritten.__module__ = function.__module__
    rewritten.__qualname__ = function.__qualname__
    rewritten._inference_manager_patch_source = source
    return rewritten
