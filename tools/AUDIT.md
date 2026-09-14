# Function audits

Each named production function has one comment above its definition or first
decorator. Nested functions and methods are included; lambdas, generated source
strings, tests and this tooling are outside the default inventory.

```python
# audit: purpose=memory.measure; effects=process; role=adapter
def gpu_used_gib(pid: int) -> float | None:
    ...
```

[audit_tags.toml](audit_tags.toml) defines the source paths, allowed categories,
tag values and their meanings. Add a tag there before using it. Use a specific
purpose describing behavior rather than a backend name. Multiple purposes or
effects use commas; each function has exactly one role. `pure` cannot be combined
with another effect. Effects cover the function and delegated local operations;
an HTTP request to a GPU server is `network`, while local GPU operations are `gpu`.
Use `unknown` when opaque callbacks prevent a reliable effects classification.

The scanner rejects unknown categories/values, missing tags, duplicate fields,
invalid combinations, misplaced comments and comments detached from functions.
Unused vocabulary is reported separately; it is not an error.

## Run

Python 3.12; standard library only. Application code is parsed, never imported.

```bash
python tools/audit_functions.py --check
python tools/audit_functions.py --output audit-output
python tools/audit_functions.py --purpose memory.measure --output audit-output/memory
python tools/audit_functions.py --previous audit-output/functions.json --output audit-output/next
```

`--root` selects another source tree. `--tags` selects a vocabulary file relative
to that root, or an absolute file. Its `paths` must stay inside the selected root.
`--check` validates the complete configured scope without pair comparisons.
Exit status is 0 for a valid inventory, 1 for source/tag diagnostics and 2 for
invalid arguments or unreadable configuration. With no output option, the report
is printed. Output files are replaced on each run; use a new directory to retain
an earlier inventory. Generated outputs are ignored by Git under `audit-output/`.

## Data and comparisons

| Output | Contents |
| --- | --- |
| `functions.json` | All functions, tags, source locations, signatures, decorators, ownership, hashes, syntactic references/calls, diagnostics and vocabulary usage. With `--previous`, added/removed/changed functions. |
| `pairs.csv` | Pairs with shared purpose tags or identical non-stub AST bodies. Includes signature/effect differences, shared call expressions and existing shared-helper roles. |
| `matrix.csv` | Symmetric function × function matrix of purpose overlap. |
| `report.md` | Review priorities, reference-review candidates, functions with several purposes, vocabulary diagnostics and inventory changes. |

Every unordered pair is compared once: A–B, A–C, B–C. Pair rows with neither
shared purposes nor identical bodies are omitted; the matrix retains their zero
purpose scores. `--purpose` restricts comparisons, while validation and the JSON
inventory still cover all configured source. Pairwise work is quadratic; narrow
the purpose when a larger codebase makes exhaustive output unwieldy.

The matrix uses **shared purpose tags / distinct purpose tags across both
functions**. A score of 1 means matching purpose sets, not duplicate behavior.
Effects and roles describe differences rather than determining which pairs are
considered. An identical body with different purpose tags appears in `pairs.csv`
even when its matrix score is zero.

AST body matches ignore comments and an initial docstring; they retain variable
names. Equal bodies can resolve different globals or have different defaults,
decorators and effects. Pass/ellipsis-only declarations are excluded from body
matches. Hashes identify source/tag changes that need another review; a line move
alone does not count. Repeated definitions with the same qualified name receive
line suffixes to distinguish them.

Call expressions are syntactic evidence, not a resolved call graph. Calls inside
nested definitions and lambdas are excluded from their enclosing function's call
list, including nested-definition defaults/decorators. Reference counts match
loaded names, attributes and explicit imports across the scanned source; unrelated
symbols can share a spelling. String-based hooks and external users can be missed.
Zero references therefore means **investigate**, never **delete automatically**.

## Review and cleanup strategy

For each promising pair, record its inputs/defaults, output contract, state owner,
effects, errors, timeouts, cancellation and dynamic callers. Choose **reuse an
existing helper**, **merge the shared portion**, **keep distinct**, **delete with
reachability evidence**, or **unresolved**. Identify the surviving Python module
and the behavior checks before editing. Review known wrappers and callers together;
a wrapper already using shared code is not an independent duplicate implementation.

Use the refreshed inventory for further comparisons. The first reviewed batch
now shares patch rewriting, CLI transport, dictionary merging, selected-device
telemetry and operational JSON reads. Those removed implementations are recorded
in the audit report; they are no longer pending candidates.

Introduce an abstraction only after the comparisons establish multiple concrete
users and a common contract. Keep native protocol interpretation inside backend
plugins. Perform cleanup in small batches, run the relevant checks, then regenerate
the inventory and compare it with the previous one. No runtime behavior is changed
by this audit tooling. Existing memory/patch fingerprints do include source comments,
so adding or changing annotations can invalidate affected learned profiles.
