from __future__ import annotations

import json
import re
import subprocess
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from .config import package_resource
from .runtime import python_executable


# audit: purpose=dependencies.inspect; effects=pure; role=shared-helper
def version_constraint(value: str) -> SpecifierSet:
    """Accept legacy bare pins and standard PEP 440 version ranges."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("a non-empty version requirement is required")
    return SpecifierSet(value if value.lstrip().startswith(('<', '>', '=', '!', '~')) else '==' + value)


# audit: purpose=dependencies.inspect; effects=pure; role=shared-helper
def combine_requirements(*groups: Mapping[str, str]) -> dict[str, str]:
    """Intersect constraints, normalizing distribution names at one boundary."""
    combined = {}
    for group in groups:
        for name, wanted in group.items():
            name = canonicalize_name(name)
            combined[name] = str(SpecifierSet(combined.get(name, '')) & (version_constraint(wanted) if wanted else SpecifierSet()))
    return combined


# audit: purpose=runtime.verify; effects=pure; role=shared-helper
def check_versions(expected: Mapping[str, str], installed: Mapping[str, str]) -> None:
    found = {canonicalize_name(key): value for key, value in installed.items()}
    errors = []
    for package, wanted in expected.items():
        actual = found.get(canonicalize_name(package), 'missing')
        constraint = version_constraint(wanted)
        try:
            compatible = constraint.contains(Version(actual), prereleases=True)
        except InvalidVersion:
            compatible = False
        if not compatible:
            errors.append(f"{package}{constraint}: expected {wanted}, found {actual}")
    if errors:
        raise RuntimeError('\n'.join(errors))


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def project_dependencies(project: Path) -> list[str]:
    """Read direct requirements from the explicitly selected project manifest."""
    return tomllib.loads(project.read_text(encoding="utf-8"))["project"]["dependencies"]


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def dependency_group(name: str) -> list[str]:
    project = tomllib.loads(package_resource("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = list(project["project"]["dependencies"])
    if name != "core":
        for item in project["dependency-groups"][name]:
            if isinstance(item, dict):
                dependencies.extend(dependency_group(item["include-group"]))
            else:
                dependencies.append(item)
    return list(dict.fromkeys(dependencies))


# audit: purpose=dependencies.inspect; effects=pure; role=shared-helper
def requirement_versions(requirements: Iterable[str]) -> dict[str, str]:
    """Read exact package pins, including direct wheel references."""
    versions = {}
    for dependency in requirements:
        if match := re.match(r"([\w.-]+)(?:\[[^]]+\])?==([^; ]+)", dependency):
            name, version = match.groups()
        elif match := re.search(r"/([\w.]+)-([\w.]+)-py\d", dependency):
            name, version = match.groups()
        else:
            continue
        versions[re.sub(r"[-_.]+", "-", name).lower()] = version
    return versions


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def pinned_versions(group: str) -> dict[str, str]:
    return requirement_versions(dependency_group(group))


# audit: purpose=dependencies.inspect; effects=filesystem,process,unknown; role=shared-helper
def installed_versions(
    python: Path,
    packages: Iterable[str] | None,
    *,
    imports: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> dict[str, str]:
    """Query packages and declared imports in the selected interpreter only."""
    code = """
import importlib
import json
import sys
from importlib.metadata import PackageNotFoundError, version, distributions

versions = {}
packages = json.loads(sys.argv[1])
if packages is None:
    packages = [distribution.metadata['Name'] for distribution in distributions()]
for package in packages:
    try:
        versions[package] = version(package)
    except PackageNotFoundError:
        versions[package] = "missing"
for module in json.loads(sys.argv[2]):
    importlib.import_module(module)
print(json.dumps(versions))
"""
    completed = subprocess.run(
        [str(python), "-c", code, json.dumps(list(packages) if packages is not None else None), json.dumps(list(imports))],
        env=None if env is None else dict(env),
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(detail or f"could not query {python}")
    return {canonicalize_name(key): value for key, value in json.loads(completed.stdout.splitlines()[-1]).items()}


# audit: purpose=runtime.verify; effects=filesystem,process,unknown; role=shared-helper
def verify_venv(
    venv: Path,
    expected: Mapping[str, str],
    *,
    imports: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> None:
    """Verify explicit recipe pins and imports without importing its runtime here."""
    installed = installed_versions(
        python_executable(venv), expected, imports=imports, env=env, cwd=cwd
    )
    check_versions(expected, installed)


# audit: purpose=dependencies.inspect; effects=filesystem,state,unknown; role=shared-helper
def catalog_patch_groups(config_dir: Path, backend: str) -> list[tuple[str, dict[Path, Path]]]:
    """Collect logical patches across every configured model and variant."""
    from .config import config_path
    from .monkey_patches import patch_groups
    from .registry import Registry

    if not config_path(config_dir).is_file():
        return []
    registry = Registry(config_dir, config_dir)
    groups = []
    for name, raw in registry.load()['models'].items():
        if raw.get('backend') != backend:
            continue
        for variant in ('plain', *(raw.get('variants') or {})):
            selector = f'{name}@{variant}'
            record = registry.get_model(selector)
            groups.extend((selector, group) for group in patch_groups(record.get('monkey_patches', []), config_dir / 'monkey_patches'))
    return groups


# audit: purpose=dependencies.inspect; effects=filesystem,state,unknown; role=shared-helper
def catalog_requirements(config_dir: Path, backend: str, *, installed=None) -> tuple[dict[str, str], dict[str, list[str]]]:
    return patch_constraints(catalog_patch_groups(config_dir, backend), installed=installed)


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def patch_constraints(groups, *, installed=None, choices=None, overrides=None) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Intersect selected implementations, never alternatives of the same patch."""
    from .monkey_patches import patch_requirements, patch_overrides, select_patch

    requirements, origins = {}, {}
    for selector, group in groups:
        if installed is not None:
            files = select_patch(group, installed)
        elif len(group) == 1:
            files = group
        elif choices is not None:
            files = [choices[tuple(group)]]
        else:
            raise RuntimeError(f'{selector}: patch variants require installed versions or installation resolution')
        for path in files:
            targets = patch_requirements(path)
            declared = patch_overrides(path)
            if overrides is not None:
                overrides.update(combine_requirements(overrides, declared))
            requirements = combine_requirements(requirements, targets)
            for package in targets:
                origins.setdefault(package, [])
                label = f'{selector}: {path}'
                if label not in origins[package]:
                    origins[package].append(label)
    return requirements, origins


# audit: purpose=runtime.select; effects=network,process; role=shared-helper
def source_release(policy: dict, constraints: Mapping[str, str], prefix: str, env: Mapping[str, str]) -> dict[str, str]:
    """Select a stable versioned Git tag and pin its peeled commit before checkout."""
    repository = env.get(prefix + '_REPOSITORY') or policy['repository']
    output = subprocess.check_output(['git', 'ls-remote', '--tags', '--', repository], env=dict(env), text=True, timeout=120)
    tags = dict(line.split()[::-1] for line in output.splitlines() if len(line.split()) == 2)
    candidates = []
    for ref, revision in tags.items():
        if ref.endswith('^{}'):
            continue
        tag = ref.removeprefix('refs/tags/')
        if not tag.startswith(policy.get('tag-prefix', 'v')):
            continue
        try:
            version = Version(tag.removeprefix(policy.get('tag-prefix', 'v')))
        except InvalidVersion:
            continue
        if version.is_prerelease or version.is_devrelease:
            continue
        revision = tags.get(ref + '^{}', revision)
        if env.get(prefix + '_REF') and env[prefix + '_REF'] != tag:
            continue
        if env.get(prefix + '_COMMIT') and env[prefix + '_COMMIT'].lower() != revision.lower():
            continue
        if SpecifierSet(constraints[policy['package']]).contains(version):
            candidates.append((version, tag, revision))
    if not candidates:
        raise RuntimeError(f"no stable release of {repository} satisfies {constraints[policy['package']]} and the configured VERSION/REF/COMMIT")
    version, tag, revision = max(candidates)
    return {'version': str(version), 'ref': tag, 'commit': revision, 'repository': repository}


# audit: purpose=runtime.install,dependencies.inspect; effects=filesystem,network,process; role=shared-helper
def resolve_recipe(plugin, project: Path, destination: Path, config_dir: Path, env: Mapping[str, str], uv: str, *, choose_version=None) -> tuple[Path, dict[str, str], dict]:
    """Resolve alternatives with uv, preferring the compatible locked backend."""
    import itertools
    import shutil
    import tempfile
    from .monkey_patches import select_patch
    from .config import backend_env_prefix

    catalog = catalog_patch_groups(config_dir, plugin.NAME)
    groups = dict.fromkeys(tuple(group) for _, group in catalog if len(group) > 1)
    if not groups:
        overrides = {}
        constraints, origins = patch_constraints(catalog, overrides=overrides)
        result = _resolve_recipe(plugin, project, destination, env, uv, constraints, origins, overrides=overrides)
        if choose_version is not None:
            recipe, child, metadata = result
            native = metadata.get('source') or {}
            version = native.get('version') or resolved_versions(recipe, plugin, child, uv).get(metadata.get('package', plugin.NAME), 'recipe lock')
            if choose_version([version]) != version:
                raise RuntimeError('install aborted: invalid version selection')
        return result
    policy = tomllib.loads((project / 'pyproject.toml').read_text()).get('tool', {}).get('inference-manager')
    if not policy:
        raise RuntimeError('patch variants require a backend version-resolution policy')
    pin = env.get(backend_env_prefix(plugin.NAME) + '_VERSION')
    best, errors = None, []
    candidates = {}
    locked = {item['name']: item['version'] for item in tomllib.loads((project / 'uv.lock').read_text())['package']}
    try:
        preferred = [tuple(next(iter(select_patch(dict.fromkeys(group), locked))) for group in groups)]
    except RuntimeError:
        preferred = []
    seen = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # ponytail: enumerate variant combinations; add solver-level alternatives if catalogs make this costly.
    with tempfile.TemporaryDirectory(prefix='patch-resolution-', dir=destination.parent) as temporary:
        for index, combination in enumerate(itertools.chain(preferred, itertools.product(*groups))):
            overrides = {}
            constraints, origins = patch_constraints(catalog, choices=dict(zip(groups, combination)), overrides=overrides)
            if pin:
                constraints = combine_requirements(constraints, {policy['package']: str(Version(pin))})
            identity = (tuple(sorted(constraints.items())), tuple(sorted(overrides.items())))
            if identity in seen:
                continue
            seen.add(identity)
            # Exact pins can prove a combination impossible without invoking uv.
            conflict = False
            for package, wanted in constraints.items():
                specifiers = SpecifierSet(wanted)
                pins = [spec.version for spec in specifiers if spec.operator == '==' and '*' not in spec.version]
                if pins and not any(specifiers.contains(pin, prereleases=True) for pin in pins):
                    errors.append(f'incompatible patch requirements: {package}{wanted}')
                    conflict = True
                    break
            if conflict:
                continue
            candidate = Path(temporary) / str(index)
            try:
                _, child, metadata = _resolve_recipe(plugin, project, candidate, env, uv, constraints, origins, overrides=overrides)
                versions = resolved_versions(candidate, plugin, child, uv)
                if native := metadata.get('source'):
                    versions[metadata['package']] = native['version']
                _, selected_origins = patch_constraints(catalog, installed=versions)
                version = Version(versions[metadata['package']])
                preference = (str(version) == locked.get(metadata['package']), version)
                metadata['patch_origins'] = selected_origins
                candidates.setdefault(version, (preference, candidate, child, metadata))
                if best is None or preference > best[0]:
                    best = (preference, candidate, child, metadata)
                    metadata['patch_origins'] = selected_origins
                if choose_version is None and (preference[0] or pin):
                    break
            except (RuntimeError, subprocess.SubprocessError) as exc:
                errors.append(str(exc))
        if best is None:
            raise RuntimeError('no compatible patch/backend combination:\n' + '\n'.join(dict.fromkeys(errors)))
        if choose_version is not None:
            selected = choose_version([str(version) for version in sorted(candidates, reverse=True)])
            if selected not in {str(version) for version in candidates}:
                raise RuntimeError('install aborted: invalid version selection')
            best = candidates[Version(selected)]
        _, candidate, child, metadata = best
        shutil.copytree(candidate, destination, dirs_exist_ok=True)
    metadata['recipe'] = str(destination)
    return destination, child, metadata


# audit: purpose=dependencies.inspect; effects=filesystem,process; role=shared-helper
def resolved_versions(project: Path, plugin, env: Mapping[str, str], uv: str) -> dict[str, str]:
    """Read uv's selected dependency graph without installing backend packages."""
    from packaging.markers import default_environment

    output = subprocess.check_output([uv, 'export', '--frozen', '--no-hashes', '--no-emit-project',
                                      '--format', 'requirements-txt', '--project', str(project)], env=dict(env), text=True)
    markers = default_environment()
    python = str(getattr(plugin, 'PYTHON_VERSION', '3.12'))
    executable = subprocess.check_output([uv, 'python', 'find', python], env=dict(env), text=True).strip()
    probe = 'import json,sys,platform; print(json.dumps(dict(python_full_version=platform.python_version(), python_version=".".join(map(str,sys.version_info[:2])), platform_python_implementation=platform.python_implementation(), implementation_name=sys.implementation.name)))'
    markers.update(json.loads(subprocess.check_output([executable, '-c', probe], env=dict(env), text=True)))
    versions = {}
    for line in output.splitlines():
        line = line.strip()
        if not line or line.startswith(('#', '-')):
            continue
        requirement = Requirement(line)
        if requirement.marker is None or requirement.marker.evaluate(markers):
            versions.update(requirement_versions([line]))
    return versions


# audit: purpose=runtime.install,dependencies.inspect; effects=filesystem,network,process; role=internal
def _resolve_recipe(plugin, project: Path, destination: Path, env: Mapping[str, str], uv: str, constraints: dict, origins: dict, *, overrides=None) -> tuple[Path, dict[str, str], dict]:
    """Resolve an installation copy; shipped declarations and active runtimes stay untouched."""
    import shutil
    from .config import backend_env_prefix
    from .runtime import _run

    manifest = tomllib.loads((project / 'pyproject.toml').read_text())
    policy = manifest.get('tool', {}).get('inference-manager', {})
    overrides = overrides or {}
    override_names = {canonicalize_name(Requirement(name).name) for name in overrides}
    if not policy:
        if overrides:
            raise RuntimeError('dependency overrides require a backend version-resolution policy')
        return project, dict(env), {}
    policy = {**policy, 'package': canonicalize_name(policy['package'])}
    prefix = backend_env_prefix(plugin.NAME)
    package = policy['package']
    if package in override_names:
        raise ValueError('dependency overrides cannot override the backend version policy')
    supported = SpecifierSet(policy.get('versions', ''))
    constraints = combine_requirements(constraints, {package: str(supported)})
    if pin := env.get(prefix + '_VERSION'):
        constraints = combine_requirements(constraints, {package: str(Version(pin))})
    source = source_release(policy, constraints, prefix, env) if policy.get('repository') else {}
    child = dict(env)
    if source:
        child.update({prefix + '_' + key.upper(): source[key] for key in ('ref', 'commit', 'repository')})
    destination.mkdir(parents=True)
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copy2(project / name, destination / name)
    if overrides:
        if 'override-dependencies' in manifest.get('tool', {}).get('uv', {}):
            raise ValueError('recipe already declares dependency overrides; merge them explicitly first')
        values = [name + constraints[canonicalize_name(Requirement(name).name)] for name in sorted(overrides)]
        path = destination / 'pyproject.toml'
        text = path.read_text()
        declaration = 'override-dependencies = ' + json.dumps(values) + '\n'
        if '[tool.uv]' in text:
            text = text.replace('[tool.uv]', '[tool.uv]\n' + declaration, 1)
        else:
            text += '\n[tool.uv]\n' + declaration
        path.write_text(text)
        print('Explicit patch dependency overrides: ' + ', '.join(values), flush=True)
    requirements = {canonicalize_name(req.name): req for item in manifest['project']['dependencies'] if (req := Requirement(item))}
    requested = []
    for name, wanted in constraints.items():
        if source and name == package:
            continue  # The native backend is checked against its selected Git revision.
        req = requirements.get(name)
        specifier = SpecifierSet(wanted)
        if req and req.url:
            continue  # Preserve wheel URL/hash; final version verification still applies.
        if req and name != package and name not in override_names:
            specifier &= req.specifier
        extra = '[' + ','.join(sorted(req.extras)) + ']' if req and req.extras else ''
        marker = '; ' + str(req.marker) if req and req.marker else ''
        # A bare name makes uv retain its old pin; >=0 explicitly clears that pin.
        requested.append(name + extra + (str(specifier) or '>=0') + marker)
    try:
        if requested:
            _run([uv, 'add', '--frozen', '--raw', '--project', str(destination), *requested], env=child, cwd=destination)
        prereleases = ['--prerelease-package', package + '=disallow'] if not source else []
        _run([uv, 'lock', '--prerelease', 'if-necessary',
              *prereleases, '--project', str(destination), '--python', str(getattr(plugin, 'PYTHON_VERSION', '3.12'))],
             env=child, cwd=destination)
    except RuntimeError as exc:
        raise RuntimeError(f'{exc}\nCompatibility requirements: {constraints}\nSelected by: {origins}') from exc
    return destination, child, {'package': package, 'supported': str(supported), 'requirements': constraints, 'dependency_overrides': {name: constraints[canonicalize_name(Requirement(name).name)] for name in overrides}, 'patch_origins': origins, 'source': source, 'recipe': str(destination)}


# audit: purpose=runtime.verify; effects=filesystem,process; role=shared-helper
def verify_overridden_dependencies(runtime: Path, overrides: Mapping[str, str], env: Mapping[str, str], uv: str) -> None:
    """Keep uv's full check; allow only recorded version-pin exceptions.

    Unknown diagnostics fail closed rather than hiding a new class of problem.
    No installed distribution metadata is modified.
    """
    expected = {canonicalize_name(Requirement(name).name): wanted for name, wanted in overrides.items()}
    installed = installed_versions(python_executable(runtime), expected, env=env, cwd=runtime)
    check_versions(expected, installed)
    result = subprocess.run(
        [uv, 'pip', 'check', '--color', 'never', '--python', str(python_executable(runtime))],
        env=dict(env), cwd=runtime, capture_output=True, text=True, check=False,
    )
    if result.returncode == 0:
        return
    diagnostics = result.stdout + result.stderr
    count, accepted = None, []
    for line in diagnostics.splitlines():
        if not line or re.fullmatch(r'Using Python .+ environment at: .+|Checked \d+ packages? in .+', line):
            continue
        if match := re.fullmatch(r'Found (\d+) incompatibilit(?:y|ies)', line):
            count = int(match[1])
            continue
        match = re.fullmatch(r'The package `[^`]+` requires `([^`]+)`, but `([^`]+)` is installed', line)
        if match:
            requirement = Requirement(match[1])
            name = canonicalize_name(requirement.name)
            if name in expected and installed[name] == match[2] and version_constraint(expected[name]).contains(match[2], prereleases=True):
                accepted.append(line)
                continue
        raise RuntimeError('dependency verification failed:\n' + diagnostics)
    if result.returncode != 1 or not accepted or count != len(accepted):
        raise RuntimeError('dependency verification failed:\n' + diagnostics)
    print('Verified dependencies; accepted explicit runtime overrides:\n' + '\n'.join(accepted), flush=True)


# audit: purpose=runtime.verify; effects=filesystem,process; role=shared-helper
def verify_resolution(runtime: Path, source: Path, env: Mapping[str, str]) -> None:
    """Recheck current patch selections as well as the generation's recorded requirements."""
    from .runtime import read_json_object
    metadata = read_json_object(runtime / 'resolution.json')
    if not metadata:
        return
    native = metadata.get('source') or {}
    installed = installed_versions(python_executable(runtime), None, env=env, cwd=runtime)
    if native:
        revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], env=dict(env), text=True).strip()
        if revision != native['commit']:
            raise RuntimeError(f'native source revision changed: {source}')
        installed[metadata['package']] = native['version']
    required, _ = catalog_requirements(Path(env['INFERENCE_MANAGER_CONFIG_DIR']), metadata['backend'], installed=installed)
    required = combine_requirements(required, {key: value for key, value in metadata['requirements'].items() if value})
    check_versions(required, installed)
