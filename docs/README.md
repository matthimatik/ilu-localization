# docs/ — GitHub Pages site

Single-page project site, served from the `master` branch
(GitHub → Settings → Pages → Deploy from branch → `master` / `/docs`).

No build step: `index.html`, `assets/css/style.css` and ES modules under
`assets/js/` (`main.js`, `problem.js` = data-driven visuals of the problem section,
`scene.js` = three.js demo viewer, `flow.js` =
"How it works" flowchart). three.js comes from the jsDelivr CDN via an import map.

## Generated files

`data/showcase.json` and `assets/img/showcase/*` are written by
`tools/build_showcase.py` from one pipeline run, so the demo, the flowchart
thumbnails and the example record all come from the same run. `runs/` is
gitignored, so these are snapshots and do not refresh themselves.

Current snapshot: scene `v4_default_1166` (synthetic v4, unseen in training),
code at `72959a2`. Runs: `D:\igd-work\ilu-localization\showcase-20261207\`.

```bash
W=D:/igd-work/ilu-localization/showcase-20261207     # any output dir
# 1. full pipeline (type-code sizing on, the default)
uv run python tools/run_pipeline.py --config $W/configs/v4_default_1166.yaml \
    --runs-root $W/runs --run-id v4_default_1166 --no-cache
# 2. the same config with lift cfg `use_type_codes: false` ("size guessed" toggle);
#    the cache replays every stage before lift
uv run python tools/run_pipeline.py --config $W/configs/v4_default_1166_guess.yaml \
    --runs-root $W/runs --run-id v4_default_1166_guess
# 3. export (ground truth: pose.jsonl beside the scene image)
uv run python tools/build_showcase.py --run $W/runs/v4_default_1166 \
    --guess-run $W/runs/v4_default_1166_guess          # --focus det-N to pick the flowchart unit
```

The config is `configs/examples/`-style (`tools/make_example_config.py`) with
the synth_v1 OCR weights set explicitly. The flowchart unit is picked
automatically: a correctly identified unit sized by its type code, with a mask
that covers only itself, preferring one whose code identify had to repair.

## Hand-written numbers

The "How well it works" section (10 unseen v4 scenes, 149 units: 124 placed,
76 exact IDs, guessed vs. type-code bars, limitations) is transcribed from
`D:\igd-work\ilu-localization\sizecode-20261205\SUMMARY.md` (same code as the
snapshot). Update it by hand after a new multi-scene evaluation.

## Preview locally

```bash
python -m http.server -d docs 8000   # → http://localhost:8000
```

The page fetches `data/showcase.json`, so opening `index.html` from the file
system does not work. Use a server.
