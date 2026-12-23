# Presentation figures

Figures for the [extension](../extension/adaptive_temps/README.md) part of the presentation, drawn from our own saved results
by `make_figures.ipynb`.

| Figure | What it shows |
|---|---|
| `0_scale_and_split` | What scale and split do, on a made-up image |
| `1_risk_coverage` | Risk–coverage curves of the large model alone, the static Duo and the Duo with a per-image scale |
| `2_extension_result` | AURC change against the static Duo when the split, the scale or both are set per image |
| `3_why_keep_the_sidekick` | AURC and NLL with and without the sidekick, with a fixed and a per-image scale |
| `4_calibration_under_shift` | ECE of the static Duo and the Duo with a per-image scale |

Figure 2 gives the change in percent of the static Duo's AURC; the extension's README gives it in percentage points.

## Drawing them

1. Open `make_figures.ipynb` with the repository's `.venv` as the kernel and run the setup cell.
2. Run a figure's cell to see the figure.
3. Run the `save(...)` cell below it to write the figure to `figures/` as PNG and PDF, replacing the old files.

**Run All also saves every figure.** The notebook needs the extension's raw results in
`extension/adaptive_temps/results/<setting>/parts/`. The values plotted in figures 1 and 2 are in `data/`.
