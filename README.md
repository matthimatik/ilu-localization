# ilu-localization

From one camera image of a container terminal to an inventory: every
container and trailer (intermodal loading unit, ILU) in view is detected,
identified by its ISO 6346 code and placed in 3D in metres.

**Project page with an interactive demo:** <https://matthimatik.github.io/ilu-localization/>

## How it works

A small DAG of stages that exchange JSON files:

```
load_image → pose (2D corners) ┐
           → instanceseg       ├→ associate → identify → lift (3D) → fuse
           → textspots (OCR)   ┘
```

Instance masks assign each recognised text to its unit. `identify` validates
the ID (check digit) and decodes the size/type code. A wrong ID is worse than
none: only codes read as-is with confident per-character OCR probabilities,
or repairs confirmed by an independent read, become `iso_code`. A read without
per-character probabilities, a lone repair, a read the OCR was unsure about at one of the
check digit's blind spots (e.g. M↔W), or disagreeing reads give no `iso_code`;
the top suggestion is kept as `suggested_code` for review (`id_status` says which). `lift` then fits the 3D box with PnP, taking the container length from
that code.

## Setup

Python ≥ 3.11 with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest      # works standalone; tests that need a backend are skipped
```

Running the pipeline needs sibling checkouts next to this repo (not vendored),
and a GPU for the vision stages:

| Directory | Used by |
|---|---|
| `../ilu-pose-estimation` | `pose`, `lift` (corner keypoints, PnP) |
| `../ilu-detection` | `instanceseg` |
| `../mmocr` (with its own venv) | `textspots` |
| `../ilu-identification` | `identify` (also in the GPU-free fixture pipeline) |

```bash
uv run python tools/run_pipeline.py                     # fixture pipeline, no GPU
uv run python tools/run_pipeline.py --config configs/examples/backends_v3_drone_137.yaml
uv run python tools/visualize_run.py                    # overlay, 3D scene, report
uv run python tools/eval_run.py                         # 3D metrics vs ground truth
```

Runs are written to `runs/<run_id>/<stage>/`. Stage outputs are cached in
`.cache/stages`; pass `--no-cache` to recompute.

## Layout

| Path | Contents |
|---|---|
| `schemas/` | pydantic models of all stage artifacts |
| `orchestrator/` | DAG engine, stage registry, backend adapters |
| `core/` | association, fusion, evaluation, visualization |
| `configs/` | pipeline YAMLs (`examples/`: one per synthetic scene) |
| `tools/` | command-line entry points |
| `docs/` | the project page (GitHub Pages) |

Details for contributors and agents: [AGENTS.md](AGENTS.md).
