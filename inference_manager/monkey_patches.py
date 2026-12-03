"""File discovery, isolated helper imports and content fingerprints for patches."""

from __future__ import annotations

import hashlib
import ast
import importlib.machinery
import importlib.util
import sys
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path, PureWindowsPath
from types import ModuleType


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def patch_metadata(path: Path) -> tuple[dict[str, str], object]:
    """Read literal compatibility metadata without executing a patch or its imports."""
    from packaging.requirements import Requirement
    from packaging.version import Version
    from packaging.utils import canonicalize_name
    from .dependencies import version_constraint

    try:
        metadata = {}
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and target.id in {'TARGET_PACKAGES', 'PATCH_VERSION'}:
                    if target.id in metadata:
                        raise ValueError(f'duplicate {target.id}')
                    metadata[target.id] = ast.literal_eval(node.value)
        targets = metadata.get('TARGET_PACKAGES')
        if not isinstance(targets, dict) or not targets or any(not isinstance(package, str) for package in targets):
            raise ValueError('non-empty literal mapping required')
        requirements = {canonicalize_name(Requirement(package + str(version_constraint(value))).name):
                        str(version_constraint(value)) for package, value in targets.items()}
        revision = metadata.get('PATCH_VERSION', '1')
        if not isinstance(revision, str):
            raise ValueError('PATCH_VERSION must be a version string')
        return requirements, Version(revision)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{path}: TARGET_PACKAGES must be a literal mapping of package names to version requirements: {exc}') from exc


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def patch_requirements(path: Path) -> dict[str, str]:
    return patch_metadata(path)[0]


# audit: purpose=patch.discover; effects=filesystem; role=shared-helper
def patch_overrides(path: Path) -> dict[str, str]:
    """Explicit install overrides must also be declared as runtime requirements."""
    from .dependencies import combine_requirements
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    values = []
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == 'DEPENDENCY_OVERRIDES' for target in targets):
                values.append(ast.literal_eval(node.value))
    if not values:
        return {}
    if len(values) != 1 or not isinstance(values[0], dict):
        raise ValueError(f'{path}: DEPENDENCY_OVERRIDES must be one literal mapping')
    overrides = combine_requirements(values[0])
    requirements = patch_requirements(path)
    if any(not wanted or requirements.get(canonicalize_name(Requirement(name).name)) != wanted for name, wanted in overrides.items()):
        raise ValueError(f'{path}: each dependency override must match its TARGET_PACKAGES requirement')
    return overrides


# audit: purpose=config.validate; effects=pure; role=shared-helper
def validate_selections(values: object) -> list[str | dict]:
    if not isinstance(values, list):
        raise ValueError("monkey_patches must be a list of relative files or directories")
    bundles = []
    for value in values:
        if isinstance(value, str):
            path = value.replace("\\", "/")
            if not path.strip() or Path(path).is_absolute() or PureWindowsPath(path).anchor or ".." in Path(path).parts:
                raise ValueError("monkey patch paths must stay within monkey_patches/")
            if path not in bundles:
                bundles.append(path)
            continue
        if not isinstance(value, Mapping) or value.keys() - {"root", "paths"}:
            raise ValueError("monkey_patches requires bundles; run inference-manager migrate-config for legacy selections")
        root = value.get("root")
        if "root" in value and (not isinstance(root, str) or not root.strip()):
            raise ValueError("monkey patch root must be a non-empty path")
        paths = value.get("paths")
        if not isinstance(paths, list) or any(
            not isinstance(path, str) or not path.strip()
            or Path(path).is_absolute() or PureWindowsPath(path).anchor
            or ".." in Path(path.replace("\\", "/")).parts
            for path in paths
        ):
            raise ValueError("monkey patch paths must be explicit relative files or directories within their root")
        bundle = {**({"root": root} if root is not None else {}), "paths": list(dict.fromkeys(paths))}
        if bundle not in bundles:
            bundles.append(bundle)
    return bundles


# audit: purpose=patch.discover; effects=filesystem; role=shared-helper
def patch_groups(values: object, base: Path) -> list[dict[Path, Path]]:
    """Each directory containing entrypoints is one patch; explicit files override it."""
    selected: dict[Path, Path] = {}
    explicit = {}
    for bundle in validate_selections(values):
        if isinstance(bundle, str):
            bundle = {"paths": [bundle]}
        root = Path(bundle.get("root", base)).expanduser().resolve()
        for value in bundle["paths"]:
            path = (root / value.replace("\\", "/")).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"monkey patch escapes its root: {value}")
            if path.is_dir():
                files = sorted(
                    item.resolve()
                    for item in path.rglob("patch_*.py")
                    if item.is_file() and "__pycache__" not in item.parts
                )
                if not files:
                    raise ValueError(f"no patch_*.py entrypoints in {path}")
            elif path.is_file() and path.suffix == ".py":
                files = [path]
                identity = path.parent if path.name.startswith('patch_') else path
                if identity in explicit and explicit[identity] != path:
                    raise ValueError(f'multiple explicit variants of patch {path.parent}')
                explicit[identity] = path
            else:
                raise ValueError(f"unknown monkey patch file or directory: {path}")
            for entry in files:
                if not entry.is_relative_to(root):
                    raise ValueError(f"monkey patch escapes its root: {entry}")
                if entry not in selected or selected[entry].is_relative_to(root):
                    selected[entry] = root
    groups = {}
    for entry, root in selected.items():
        groups.setdefault(entry.parent if entry.name.startswith('patch_') else entry, {})[entry] = root
    for directory in groups:
        if any(other != directory and other.is_relative_to(directory) for other in groups):
            raise ValueError(f'patch entrypoints must be in leaf patch directories: {directory}')
    return [{explicit[directory]: files[explicit[directory]]} if directory in explicit else files
            for directory, files in groups.items()]


# audit: purpose=patch.discover; effects=filesystem; role=shared-helper
def patch_files(values: object, base: Path, *, installed: Mapping[str, str] | None = None) -> dict[Path, Path]:
    """Discover candidates, or select one implementation per patch for an installation."""
    return {path: root for group in patch_groups(values, base)
            for path, root in (select_patch(group, installed) if installed is not None else group).items()}


# audit: purpose=runtime.select; effects=filesystem; role=shared-helper
def select_patch(files: Mapping[Path, Path], installed: Mapping[str, str]) -> dict[Path, Path]:
    """Prefer strictly narrower compatible requirements, then the newest patch revision."""
    from packaging.specifiers import SpecifierSet
    from .dependencies import check_versions

    compatible, failures = {}, []
    for path in files:
        targets, revision = patch_metadata(path)
        try:
            check_versions(targets, installed)
        except RuntimeError as exc:
            failures.append(f'{path}: {exc}')
            continue
        compatible[path] = ({key: SpecifierSet(value, prereleases=True) for key, value in targets.items()}, revision)
    if not compatible:
        raise RuntimeError('no compatible patch implementation:\n' + '\n'.join(failures))
    # packaging implements PEP 440 set containment, including exclusions and wildcards.
    narrowest = []
    universal = SpecifierSet('', prereleases=True)
    for path, (targets, revision) in compatible.items():
        for other, (constraints, _) in compatible.items():
            if other == path:
                continue
            keys = targets.keys() | constraints.keys()
            try:
                subset = all(constraints.get(key, universal).is_subset(targets.get(key, universal)) for key in keys)
                equal = all(targets.get(key, universal).is_subset(constraints.get(key, universal)) for key in keys)
            except ValueError:  # Arbitrary === identifiers have no ordered version range.
                subset = equal = False
            if subset and not equal:
                break
        else:
            narrowest.append((revision, path))
    newest = max(revision for revision, _ in narrowest)
    winners = [path for revision, path in narrowest if revision == newest]
    if len(winners) != 1:
        raise RuntimeError('ambiguous patch implementations: ' + ', '.join(map(str, winners)))
    return {winners[0]: files[winners[0]]}


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=shared-helper
def apply_patches(bundles: object, base: Path) -> None:
    """Validate and select patches in the current runtime, then apply in global order."""
    groups = patch_groups(bundles, base)
    packages = {package for group in groups for path in group for package in patch_requirements(path)}
    installed = {}
    for package in packages:
        try:
            installed[package] = package_version(package)
        except PackageNotFoundError:
            installed[package] = 'missing'
    files = {path: root for group in groups for path, root in select_patch(group, installed).items()}
    modules = [(path, load_module(path, root)) for path, root in files.items()]
    for path, module in modules:
        if not callable(getattr(module, 'apply', None)):
            raise RuntimeError(f'patch {str(path)!r} must define apply()')
        if not isinstance(getattr(module, 'APPLY_LAST', False), bool):
            raise RuntimeError(f'patch {str(path)!r} APPLY_LAST must be boolean')
    modules.sort(key=lambda item: bool(getattr(item[1], 'APPLY_LAST', False)))
    for _, module in modules:
        module.apply()


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=shared-helper
def load_module(path: Path, root: Path | None = None) -> ModuleType:
    """Use a namespace per bundle so relative helper imports cannot collide."""
    root = (root or path.parent).resolve()
    prefix = (
        "_inference_manager_patches_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    )
    parts = path.parent.relative_to(root).parts
    for depth in range(len(parts) + 1):
        name = ".".join((prefix, *parts[:depth]))
        if name not in sys.modules:
            directory = root.joinpath(*parts[:depth])
            initializer = directory / "__init__.py"
            if initializer.is_file():
                spec = importlib.util.spec_from_file_location(
                    name, initializer, submodule_search_locations=[str(directory)]
                )
                package = importlib.util.module_from_spec(spec)
                sys.modules[name] = package
                spec.loader.exec_module(package)
                continue
            package = ModuleType(name)
            package.__path__ = [str(directory)]
            package.__package__ = name
            package.__spec__ = importlib.machinery.ModuleSpec(
                name, None, is_package=True
            )
            sys.modules[name] = package
    name = ".".join((prefix, *parts, path.stem))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load monkey patch: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# audit: purpose=identity.hash; effects=filesystem; role=shared-helper
def fingerprints(files: Mapping[Path, Path]) -> list[dict[str, str]]:
    digests = {}
    for root in dict.fromkeys(files.values()):
        digest = hashlib.sha256()
        # Hash helpers and assets, but documentation must not invalidate a live model.
        for path in sorted(root.rglob("*")):
            name = path.name.upper()
            if (
                not path.is_file()
                or "__pycache__" in path.parts
                or path.suffix in {".pyc", ".pyo"}
                or path.suffix.lower() in {".md", ".rst", ".adoc"}
                or name in {"LICENSE", "LICENCE", "NOTICE", "COPYING", "AUTHORS", "COPYRIGHT"}
                or (path.suffix.lower() in {"", ".txt"} and name.startswith(
                    ("LICENSE-", "LICENCE-", "NOTICE-", "COPYING-", "AUTHORS-")))
                or name in {"LICENSE.TXT", "LICENCE.TXT", "NOTICE.TXT", "AUTHORS.TXT", "COPYING.TXT"}
            ):
                continue
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        digests[root] = digest.hexdigest()
    return [
        {"name": str(path), "sha256": digests[root]} for path, root in files.items()
    ]
