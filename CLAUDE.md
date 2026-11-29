# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

`statools` reimplements the lab's spatial-transcriptomics models as GPU kernels
that run through **wgpu/Vulkan with no CUDA and no torch**. numpy is the host
array type; every model computation is WGSL. Read `PORTING.md` first — it is the
authoritative document for each port's status, the measured comparisons, the
design decisions and the dependency policy; `README.md` is the usage entrance.
`docs/api.md`, `docs/acceptance.md` and `docs/packaging.md` are Chinese planning
documents (pre-release), not the contract.

## Codebase memory: query the graph before grep/read loops

This repository is indexed in the codebase-memory MCP under a
path-derived project name (confirm it with `list_projects`; the name follows
the checkout, not the package). For any structural question — where a
symbol lives, what calls it, how an entry point reaches a kernel, what the
module graph looks like — **query the graph first**. Do not walk the tree with
repeated `Grep`/`Read` when the graph already has the answer.

| Question | Tool |
| --- | --- |
| Where is X? What calls X? What does X call? | `search_graph` (`query`, `name_pattern`, `qn_pattern`, `file_pattern`) |
| How are A and B connected? | `trace_path` |
| Show this symbol's source | `get_code_snippet` |
| Multi-hop: "how does `stagate` reach `Device.gemm`?" | `query_graph` |
| Layers, boundaries, entry points, hotspots, clusters | `get_architecture` |
| Literal text, an error string, a constant inside a symbol | `search_code` (`mode=compact|full|files`) |
| Verify a path the graph cited | `check_index_coverage` |
| Exact file text, and always before `Edit` | `Read` |

Rules of use:

- Results are paged. Follow `next_offset` rather than setting `limit` to the
  maximum.
- The session's own project index auto-refreshes. Call `index_status` before
  re-indexing; use `index_repository` for another checkout or after a large
  batch of file changes (`mode="full"`, optionally `async=true`).
- `check_index_coverage` is best-effort. If it reports a file or scope as
  uncovered — or the graph has no node for a string you need — fall back to
  `Read`/`Grep` there and say so.
- The MCP tools are deferred: load their schemas first with
  `ToolSearch("select:mcp__codebase-memory__search_graph,...")`.
- Names repeat across modules (`select_hvg` exists in `prep.py` and in
  `kernels/stavag.py`). Copy the full `qn` from `search_graph` when calling
  `get_code_snippet` or `trace_path`; a short name can resolve to the wrong
  symbol.
- `kernels/core.py` is the largest file (2.6k lines) and `tools/` is excluded
  from the wheel but indexed; both are worth querying rather than reading whole.

Example of the intended loop — answer a "how does it work" question without
opening files:

```text
search_graph(query="entry point", file_pattern="src/statools/stagate.py")
trace_path(function_name="<qn from above>", direction="outbound", depth=3)
get_code_snippet(qualified_name="<qn of the interesting callee>")
query_graph("MATCH ...")   # only for multi-hop/aggregation
```

Open a file with `Read` when you are about to edit it, or when the graph says
the path is uncovered.

## Commands

Run everything from the repository root with the environment where the package
is installed. The checkout's `.venv` (Python 3.12) already has it editable.

```bash
uv venv --python 3.11 && uv pip install -e .   # fresh setup
source .venv/bin/activate                       # or use .venv/bin/python

python -m statools doctor                       # adapter, driver, optional engines (JSON)
python -m statools schema                       # every registered tool's signature as JSON
python -m statools skill                        # render src/statools/plugin from the registry
python -m statools skill --check                # exit 1 when the shipped skill is stale
python -m statools skill --path                 # the plugin root a host passes to --plugin-dir
python -m statools run <tool> --in x.npz --out dir   # one entry point, with its record

python -m tests.quick                           # device-free unit tier (~2 s)
python -m tests.quick mnn                       # substring filter on test names

python -m tests.check_epoch                     # one L0 differential check (needs a GPU)
python -m tests.check_all                       # every tests/check_*.py, 900 s each
python -m tests.check_all --only conv 6         # substring filter + timeout override

uvx ruff check src tests tools                  # lint (ruff is not installed in .venv)
./scripts/ci_local.sh                           # lint + unit + contract checks (~minutes)
./scripts/ci_local.sh --full                    # also every L0 differential (~15 min)
```

There is no pytest and no test dependency: `tests/quick` is a hand-rolled
runner over plain `test_*` functions, and every `tests/check_*.py` is a script
whose **exit code is the verdict**. `check_all` runs each check in a child
process with a deadline because a GPU shader with a zero grid stride stops the
queue instead of erroring — a hang must be reported as a failed check, not as a
terminal that never returns.

Reproduction drivers live under `tools/` and are run directly:
`python tools/run_l2_stagate.py 1000`, `python tools/torch_diff_<tool>.py`.
Four checks import `tools.run_stagate.graph`, so `tools/` must stay in the
checkout even though it is not packaged in the wheel.

## Architecture

Three layers, and the boundary between them is the main thing to understand:

| Layer | Location | Responsibility |
| --- | --- | --- |
| Public entry points | `src/statools/<tool>.py` | Typed signature, host preprocessing, graph construction, calls the engine, clustering, in-place write-back, provenance. `stagate`, `stalocator`, `stacame` and `seareg` exist so far; the rest of the fourteen are engines only. |
| Engines | `src/statools/kernels/<tool>.py` | WGSL shaders plus a Python driver class (`Epoch`, `Stage`, `Stax`, `Step`, …). One kernel module may contain several model halves. |
| Shared machinery | `src/statools/kernels/core.py` | `Device`, `Graph`, strided GEMM/vec4 GEMM, convolution + backward, per-edge passes, reductions, optimisers, bind-group cache. |

`statools.stage` (the function a caller invokes) and
`statools.kernels.stage` (the engine it drives) coexist deliberately — do not
collapse the naming.

### The device model

- **Buffers are resident.** A step submits dispatches over buffers that already
  exist. Never allocate a uniform or bind group per dispatch: it costs ~87 µs
  of host time per call.
- Buffers are registered by name (`device.register(scope_dict, ...)`) and
  resolved with an optional per-module `scope` first, then globally. Two model
  halves in one process may both own a `w1`; always pass the module's scope.
  Re-registering a name with a new buffer is allowed and intentional.
- Bind groups are cached by `(pipeline, buffer objects)`; uniforms are rewritten
  in place.
- A tool with its own shaders defines a module-level `SHADERS` dict and an
  `attach(dev)` that adds them to `dev.pipe` once. Do not edit `core.SHADERS`
  for a tool-local kernel.
- Use `dev.grid(n)` (not a raw element count) for elementwise passes: WebGPU
  caps dispatches at 65535 workgroups and the kernel sweeps in passes. A zero
  grid stride is a hang, not an error; `Device.dispatch` rejects it.
- `wgpu` is imported lazily in `core._wgpu()`. Host-side helpers must import
  without a device; the quick tier enforces this by failing if `wgpu` lands in
  `sys.modules`.

### Public-tool contract

A tool is "wrapped" only when all of these pieces exist (see `docs/api.md`):

1. a typed function with `Annotated[..., Param(...)]` metadata and keyword-only
   parameters;
2. `@tool` registration in `_registry.py`, from which `describe()` and
   `python -m statools schema` emit the schema — **never hand-write a schema**;
3. `ToolError(code, message, fix=..., retry_with=...)` for every failure path.
   Codes must already be in `errors.CODES`; this package owns that list -- add
   the code to `errors.RAISED` in the same change that raises it, and
   `tests/check_codes.py` keeps the two in step;
4. a docstring with summary, `Use when`, `Not for`, `Writes`;
5. a contract test `tests/check_<tool>_api.py`;
6. a card in `statools._cards.CARDS`: the question it answers, why it is the
   one, `requires` (what the input must carry, each row naming the refusal
   code that enforces it or None), `fails_as` (what a wrong answer looks like)
   and `cost`. The card's
   question and why *are* the skill's router row (the renderer reads
   `TOOLS[id]["card"]`, so there is no second table), and "not for" is read
   from the docstring's `Not for` section by `not_for_of`, never copied into
   the card. Registering without a card raises at import;
7. an in-place write through `_state.publish(obj, tool, provenance, obsm=...,
   obs=..., uns=...)`, never `obj.uns["statools"] = provenance`. Publish deletes
   the tool-named keys this run did not write (a key written only for some
   inputs must not survive a run that no longer produces it) and keeps one
   record per tool under `uns['statools']['runs']`, so a second tool does not
   erase the first's record. The `obsm`/`obs`/`uns` lists are the keys the run
   wrote; keys whose name belongs to no tool (`obs['domain']`) are overwritten,
   never swept.

Two input forms, one result shape: an AnnData-like object (`obs`/`obsm`/
`layers`, duck-typed — **anndata is never imported**) is written in place and
returned; a dict of arrays returns that tool's `Result` dataclass. Each tool
owns its `Result`; do not introduce a shared one.

Shared preprocessing lives in `src/statools/prep.py` (`normalise`,
`select_hvg`, `reduce_pca`, `prepare` → `Prep`). Its invariants matter: rows
stay in the input's spot order, columns follow the input's gene order, and the
HVG *set* is the only thing a flavour changes. New tools should delegate here
rather than copy preprocessing — per-tool copies caused all three stacame T4
failures. Extract a new shared module only when a second tool needs the same
thing; once is a coincidence.

### Dependencies

numpy and wgpu are the only runtime dependencies. Everything else is an optional
extra imported lazily at its one call site, and earns its place only if it is
"part of what the method is":

- `[knn]` scikit-learn — STAligner's MNN search (upstream calls it too);
- `[prep]` scanpy + scikit-misc — `seurat_v3` HVG;
- `[lgbm]` lightgbm — STAVAG's statistic *is* a boosted tree, deliberately not
  reimplemented;
- `[keras]` h5py — the Keras VGG16 weights in one check;
- `[cluster]` pymclustR — mclust for clustering;
- `[check]` the oracles used by the L0 checks.

Do not add matplotlib/seaborn, torch, numba, or a compiled extension.
The OT solver and other "one formula" pieces are written out on purpose.

## Testing model

Each rung answers a different question; keep them distinct when adding a tool.

- **unit** (`tests/quick/`) — pure host functions, no device. Add a `test_*`
  function to an existing module and register the module in
  `tests/quick/_runner.py` if it is new.
- **L0** (`tests/check_<tool>.py`) — compare the port against a second,
  independently written float64 implementation of the same formulae. The
  reference lives in the check, not in the kernel. Each check sets its own bar
  from measured float32 noise. Add a check for every new kernel.
- **L0t** (`tools/torch_diff_<tool>.py`) — the authors' torch model from
  identical weights, one optimiser step, parameter deltas compared. Needs two
  interpreters, so it is not part of `check_all`. This is what catches sign
  errors and mis-transcribed formulae that the float64 references share.
- **L2** (`tools/run_l2_<tool>.py`) — reproduce the tool's tutorial on its own
  data and seed. Data paths come from `tools/_data.py` and the machine-local
  `tools/.data_root` / `tools/.spatia_root` (gitignored).

When adding a kernel, the expected deliverables are: the engine, its L0 check,
its optional L0t differential, its L2 driver, a `@tool` entry point, an
`_api` contract check, and any new failure codes. Shapes must follow the tool's
golden run, not a toy size — a module's cost is the cost of that step at the
size the paper ran it.

## Gotchas

- **Shapes and layouts are checked at the host boundary.** A transposed operand
  in `gemm` is a valid call (`A`/`B` are stride pairs), so a wrong stride will
  compute quietly.
- **Compensated summation** (`kadd` in `core.HDR`) is used because a
  per-thread reduction's error grows with row count and exceeds the checks'
  bars. Keep it in new reduction shaders.
- **Speed precedence over the original is not the goal**; arithmetic agreement
  and tutorial reproduction are. Do not "improve" a formula.
- `statools.__version__` comes from installed metadata; a never-installed
  checkout reports `0+unknown` rather than a second literal.
- The package is 0.x: renaming public functions is allowed, but once something
  is used it follows NEP 23 (two minor releases of `DeprecationWarning` with
  `stacklevel` set).
