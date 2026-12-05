![NanoCast · Udgam Labs](./assets/banner.png)

**UDGAM LABS** · Weather model · a 10-day global forecast in about 3 seconds in your browser

# NanoCast

NanoCast-40M is a small global weather model. From two snapshots of the atmosphere 6 hours apart, it predicts the
next 6 hours, and repeats that 40 times for a 10-day forecast of the whole planet on a 1.5° grid. The model is one
80.2 MB ONNX file that runs on your own graphics chip inside Chrome or Edge, through WebGPU. This repository has the web
demo, a Python example, the model, export and evaluation code, and the code that builds today's starting state from
NOAA's GFS.

[Model card](https://huggingface.co/udgamlabs/NanoCast-40M) · [Try it](https://huggingface.co/spaces/udgamlabs/NanoCast) · [udgamlabs.com](https://udgamlabs.com/models/nanocast)

<p align="center"><img src="assets/ian_wind_d3.jpg" alt="Hurricane Ian, 10 m wind speed 72 hours after the start: NanoCast's forecast on the left, ERA5 on the right" width="100%"></p>

<sub>Hurricane Ian, 10 m wind speed. Started from ERA5 on 25 Sep 2022, 00 UTC; NanoCast at +72 h (left) and ERA5 at
the same time (right).</sub>

## Get started

### Run the demo in your browser

```bash
git clone https://github.com/udgamlabs/nanocast && cd nanocast/web
python3 -m http.server 8000
```

Open http://localhost:8000 in Chrome or Edge and press **Run the 10-day forecast**. The model (80 MB) and its
`config.json`, statistics and static fields download from Hugging Face. The storm replays and a fallback starting
state come from the [Hugging Face Space](https://huggingface.co/spaces/udgamlabs/NanoCast) (set in `index.html`), so
this repository stays small. To serve the model files yourself, open the page with `?base=<folder URL>/`.

### In Python (ONNX Runtime)

```bash
pip install -r examples/requirements.txt
python examples/forecast.py                          # Hurricane Ian, compared with ERA5
python examples/forecast.py --lat 51.5 --lon -0.13   # also a 10-day series for one place
```

It downloads `config.json`, the model, the statistics, the static fields and a sample start from Hugging Face, runs 40
steps on the CPU (7 to 12 seconds on a Mac mini) and prints the storm's lowest pressure against ERA5:

```text
NanoCast-40M: start 2022-09-25 00:00 UTC, 40 steps of 6 h
Hurricane Ian, lowest sea-level pressure in the Gulf box (hPa):
  + 24 h  NanoCast  1003.7   ERA5  1001.5
  + 72 h  NanoCast   996.1   ERA5   992.0
  +120 h  NanoCast   997.2   ERA5   993.0
```

`--start FILE --time 2026-12-02T00:00` runs from your own start (for example one made by `src/gfs_snapshot.py`),
`--out forecast.npz` saves the surface fields, and `--local DIR` reads the model files from a folder.

### In your own page (JavaScript)

The model card has a short [JavaScript example](https://huggingface.co/udgamlabs/NanoCast-40M#in-the-browser-javascript-chrome-or-edge-with-webgpu).
`web/app.js` is the complete version: it fills in the sunlight forcing (`web/physics.js`), keeps the 40 steps on the GPU
and draws the globe.

## How it works

Each step is one call to the model:

1. **The state goes in.** 44 channels on a 121 × 240 grid: geopotential, temperature, wind and humidity at 8 pressure
   levels (1000 to 100 hPa), plus 2 m temperature, 10 m wind and sea-level pressure, at time t (`x_prog`) and 6 hours
   earlier (`x_prev`), each normalized with `stats.json`.
2. **The forcings go in.** Orography, land-sea mask, sin and cos of latitude, and top-of-atmosphere sunlight at t and
   t + 6 h (`x_forc`), computed from the date and time with a standard astronomical formula.
3. **The model predicts the change.** A U-Net on the sphere with six global attention layers in the middle (39.9M
   parameters) predicts the next 6 hours (`next_prog`) and the rain over those hours (`diag`, as log(1 + mm)).
4. **Repeat.** `next_prog` becomes `x_prog` and the old `x_prog` becomes `x_prev`. 40 steps make 10 days.

| Name | Type | Shape | What it is |
|---|---|---|---|
| `x_prog` (in) | float16 | [1, 44, 121, 240] | The state at t, normalized |
| `x_prev` (in) | float16 | [1, 44, 121, 240] | The state at t − 6 h, normalized |
| `x_forc` (in) | float16 | [1, 6, 121, 240] | The six forcings |
| `next_prog` (out) | float16 | [1, 44, 121, 240] | The state at t + 6 h, normalized |
| `diag` (out) | float16 | [1, 1, 121, 240] | 6-hour rain, log(1 + mm) |

`config.json` in the model repository lists every channel, its units and storage offset, and the file layouts.

### Today's start

The model was trained on ERA5, which is published months after the fact. For today's forecast the demo starts from
NOAA's Global Forecast System (GFS) analysis instead:

1. `src/gfs_snapshot.py` finds the newest GFS cycle on NOAA's public bucket on AWS, downloads only the 44 fields it
   needs for that cycle and the one 6 hours earlier (byte ranges from the `.idx` files, about 25 MB, no account), and
   regrids them from 0.5° to the model's 1.5° grid.
2. It writes the two states as one float16 file (5.1 MB, the same layout as the sample start) and a small JSON file
   with the cycle time.
3. On udgamlabs.com a job runs this every 6 hours and serves the result at
   `https://udgamlabs.com/api/nanocast/live/latest.json` and `latest.bin`. The demo loads those; if they cannot be
   reached it uses the snapshot bundled with the Space.

```bash
pip install numpy eccodes
python src/gfs_snapshot.py --out-dir live/          # writes live/gfs_latest.bin and gfs_latest.json
python examples/forecast.py --start live/gfs_latest.bin --time "$(python -c 'import json;print(json.load(open("live/gfs_latest.json"))["cycle_utc"][:16])')"
```

GFS starts work but are not ERA5, and we have not yet scored forecasts from them over a season.

### The rest of the code

- `src/model.py`: the network (`build_model("g2_40m_v2", 121, 240, norm_type="bn", c_prog=44, two_step=True)`).
- `src/physics.py`: channels, storage units, sunlight and latitude weights.
- `src/data_prep.py`: downloads ERA5 at 1.5° from the WeatherBench 2 archive and builds the training arrays (about
  168 GB).
- `src/train.py`: the training script (one-step updates, then the rollout curriculum); it also fine-tunes the released
  weights.
- `src/checkpoint.py`: loads either the released `nanocast_40m.safetensors` or a `.pt` checkpoint from `train.py`.
- `src/eval_wb2.py`: scores a checkpoint on a held-out year (00 and 12 UTC starts, 40 steps, latitude-weighted RMSE and
  anomaly correlation against ERA5).
- `src/export_onnx.py`: exports a checkpoint to float16 ONNX and checks it against PyTorch.

### Fine-tuning

The PyTorch weights are on Hugging Face as `nanocast_40m.safetensors` (159.5 MB, float32, the EMA weights the ONNX file
was exported from). `src/train.py` is the script NanoCast was trained with; started from those weights, it fine-tunes
them, for example on recent years or with a longer rollout.

```bash
pip install -r requirements-train.txt
hf download udgamlabs/NanoCast-40M nanocast_40m.safetensors stats.json --local-dir released

# ERA5 at 1.5° for the period you want (2021 here: about 3.8 GB)
python src/data_prep.py --res 240x121 --levels 8 --start-date 2021-01-01T00:00 --end-date 2021-12-31T18:00 \
  --train-end 2021-12-31T18:00 --out data_2021 --skip-clim

# One-step updates, then a short rollout curriculum (K:steps:learning rate[:batch])
python src/train.py --data-dir data_2021 --out-dir runs/ft --init-from released/nanocast_40m.safetensors \
  --stats-from released --two-step --batch-size 8 --lr 3e-5 --stage1-steps 5000 \
  --curriculum "2:1000:2e-5,4:1000:1e-5" --val-year 2021 --load-in-ram

# Back to float16 ONNX for the browser or ONNX Runtime
python src/export_onnx.py --ckpt runs/ft/milestones/rollout_k4_g7000.pt --out runs/ft/nanocast_ft_fp16.onnx
```

- Keep `--stats-from released`: the weights expect inputs normalised with the pretraining statistics, not ones computed
  from your period. Keep `--two-step`: the model reads the state at t and at t − 6 h.
- `train.py` writes `final_ema.safetensors` and step-numbered `.pt` checkpoints; `export_onnx.py` and `eval_wb2.py`
  (with `--stats-from released`) take either format.
- Choose a validation year you don't train on if you want an honest check; score on a held-out year with `eval_wb2.py`.
- If you publish a fine-tuned model, set `base_model: udgamlabs/NanoCast-40M` in its model card, so it links back.

What we checked [MEASURED, 5 Dec 2026, Mac mini, Apple GPU]: the safetensors weights exported with `export_onnx.py`
give the released ONNX file byte for byte (same SHA-256); 40 fine-tuning updates on six days of January 2022 ran in
about 25 seconds, and the day-1 error before them (Z500 about 58 m²/s²) matches the published score. We have not run a
full fine-tune.

## Results

Held-out year 2022, 730 starts, 1.5° grid, global, RMSE against ERA5 [MEASURED by us, 2 Dec 2026]; the other models'
scores are the published WeatherBench 2 numbers for 2022 at the same grid [EXTERNAL, not re-run by us]. Lower is
better.

| | 2 m temp, day 1 (°C) | 2 m temp, day 5 | Z500, day 3 (m²/s²) | Z500, day 7 | Pressure, day 5 (Pa) |
|---|---:|---:|---:|---:|---:|
| **NanoCast-40M** | **0.81** | **1.57** | **172** | **548** | **345** |
| ECMWF IFS HRES | 0.90 | 1.53 | 139 | 523 | 312 |
| GraphCast | 0.50 | 1.24 | 122 | 460 | 273 |
| Aurora | 0.85 | 1.35 | 121 | 444 | 267 |
| Pangu-Weather | 0.57 | 1.40 | 134 | 503 | 297 |
| Climatology | 2.55 | 2.55 | 810 | 811 | 718 |

Z500 anomaly correlation stays above 0.6 for about a week (0.757 at day 7). No NaN in 1,462 ten-day forecasts (2020 and
2022). 40 steps took 2.4–3.4 s in Chrome on a Mac mini (WebGPU), depending on what else the page draws; not yet
measured on other machines. The full tables, for days 1 to 10 and more variables, are in the
[model card](https://huggingface.co/udgamlabs/NanoCast-40M#results).

## Where it falls short

- **A coarse grid.** About 166 km between grid points: a regional forecast, not a street-level one. Hurricanes come out
  broad and shallow.
- **Behind the large models.** It trails GraphCast and Pangu-Weather on every score above, Aurora on all but day-1 2 m
  temperature, and ECMWF's HRES on most scores in the first week.
- **Skill fades after about a week**, and there is no ensemble or measure of how sure it is.
- **Rain is not scored**, and the ERA5 comparison for past storms has no rain field.
- **Today's start comes from GFS, not ERA5**, and those forecasts are not yet scored.
- **Not for safety decisions.** For warnings, use your national weather service.

## Files and checksums

The released files are on Hugging Face ([udgamlabs/NanoCast-40M](https://huggingface.co/udgamlabs/NanoCast-40M)).
SHA-256:

```text
44368d8b2ea683d1401fd2cc68ad5a183d36741374f87eb77224246702e12df7  nanocast_40m_fp16.onnx
b62d7159f2fa786cae21dfc5e14836e6df89d9f4c7f45d94f5788db4c9741d34  nanocast_40m.safetensors
fe7c4f1d804a248d8f930acefde2950a3b309d6f73fc2b0e0f2d4d7e66e6f2ca  config.json
95ccda2acc8d2ec90ca631a497503d15f0c297b0e142e8b68c0d68b29bacb8d8  stats.json
fe94026abb1a71efc7608295ea8d5ab610936aa1528bc0b1acc78ce52628f9ec  static_240x121.bin
4638b0590732c7229d0aa1aa00ad12f114126e7be40416cab2bbc23006425382  samples/ian_2022-09-25T00Z.bin
bdef63907a83c909f054d2af1a311b075ea7b2f6c2563aab64f6cd2769ad891c  samples/ian_2022-09-25T00Z_era5_truth.bin
```

## Licence

Apache-2.0 (see `LICENSE`), for the code here and for the model weights. The training data and the files derived from
it come from ERA5 (Copernicus Climate Change Service, CC-BY-4.0); see `NOTICE`. Generated using Copernicus Climate
Change Service information (2026). Neither the European Commission nor ECMWF is responsible for any use that may be
made of the Copernicus information or data it contains.

NanoCast by Udgam Labs.

---

**About Udgam Labs.** Udgam Labs is an independent AI research lab. We work from first principles: before we build, we understand why things work, whether we are training a model, fine-tuning one or applying AI to a new problem. Udgam (उद्गम) is Sanskrit for origin. [udgamlabs.com](https://udgamlabs.com)
