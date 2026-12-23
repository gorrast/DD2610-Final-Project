"""Writes run_dynamic_duos.ipynb (run: python make_notebook.py). Edit this file, not the notebook's code cells."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Extension · Dynamic Duos (adaptive per-image temperatures)

**Question.** The Asymmetric Duo combines base and sidekick with two *fixed* temperatures, $z = z_L/(2T_L) + z_S/(2T_S)$.
The authors suggest making this weighting depend on the input ("Dynamic Duos", their unfinished sketch is
`original_code/evaluate/3dy_duo_temp_scale.py`). Does a per-image weighting improve the Duo's uncertainty, and does a gain
fitted on in-distribution data survive a distribution shift (ImageNet → ImageNetV2)?

**Framing.** Following Erik's oracle notebook (`kaggle_dynamic_duo_oracle.ipynb`), write the Duo as *scale × split*,
$z = s\,[a\,z_L + (1-a)\,z_S]$: the split $a$ is *who to trust*, the scale $s$ is *how sure*. Each can be made per-image.

| Step | What |
|---|---|
| 1 · Oracle headroom | Upper bounds that see the test labels (Erik's): best per-image split, best possible confidence ranking |
| 2 · Learned Dynamic Duos | Residual heads that start at the static Duo, fitted on the **validation** split only (λ by 5-fold CV NLL) |
| 3 · Evaluation | Authors' metric code on test; paired bootstrap 95% CIs of the change against the static Duo |
| 4 · Where it acts | Agreeing vs disagreeing images; the learned per-image temperatures |
| 5 · Two checks | Is the sidekick needed for the gain? Is a *per-image* scale needed, or would one retuned scale do? |

Methods (all in `dynduo.py`): `split` / `scale` / `both` per-image weights, with inputs `agree` (a lookup table: one
temperature setting for images where base and sidekick agree, one where they disagree), `summary` (a few statistics of each
model's logits), or `full` (both logit vectors), plus the authors' unregularised 3dy recipe as a reference.

**Settings.** Caltech-256: fit on Caltech val, test on Caltech test. ImageNet: fit on ImageNet val (≈2.5k images), test on
ImageNet test *and* ImageNetV2 (shifted, nothing refitted). The static Duo uses Part A's fitted temperatures, so the
baseline is Part A's result.

**Running.** Logits only, no images and no forward passes. GPU strongly recommended (RTX 3080: about 45 min for
Caltech-256, 1 h for ImageNet with ImageNetV2, and a few minutes for the checks in step 6; CPU works but is slow). The first ImageNet run downloads ≈5.2 GB of logits from Hugging Face (needs `HF_TOKEN`
or `huggingface-cli login` with read access to `dd2610-asymmetric-duos/DD2610`) and caches them as `.pt` files. Every Duo
is saved to `results/<setting>/parts/` as it finishes, so an interrupted run resumes where it stopped (`FORCE = True`
recomputes). Tables go to `results/<setting>/<test>/`, figures to `results/figures/`."""))

cells.append(code(r"""# ---- settings ----
RUN = ['caltech256', 'imagenet']      # settings to run; 'imagenet' scores both ImageNet test and ImageNetV2
DUOS = None                           # None = all 12; or e.g. ['vit+resnet50', 'convnext+resnet50'] for a quick try
N_BOOT = 1000                         # bootstrap resamples of the test images
FORCE = False                         # True: recompute Duos already saved in results/<setting>/parts/
SELECTED_DUO = 'vit+resnet50'         # the Duo shown in detail in step 4
FIG_METHODS = ['scale, agree/disagree', 'both, agree/disagree', 'split, summary, linear', 'scale, summary, linear',
               'both, summary, linear', 'both, full logits, linear (regularised 3dy)',
               '3dy recipe on raw logits (authors, unregularised)']"""))

cells.append(md("## 0 · Environment"))
cells.append(code(r"""import sys, platform
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display

HERE = Path.cwd()
assert (HERE / 'dynduo.py').exists(), 'start Jupyter in extension/adaptive_temps/ (or os.chdir there)'
sys.path.insert(0, str(HERE))
import dynduo as dd

CACHE, RESULTS, FIGS = HERE / '.cache', HERE / 'results', HERE / 'results' / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(f'python {platform.python_version()}, torch {torch.__version__}, device {dd.DEV}',
      f'({torch.cuda.get_device_name(0)})' if dd.DEV == 'cuda' else '')
TESTS = [t for s in RUN for t in dd.SETTINGS[s]['tests']]
LABEL = {'caltech256': 'Caltech-256', 'imagenet': 'ImageNet', 'imagenet_v2': 'ImageNetV2 (shift)'}
COLOR = {'caltech256': '#257de0', 'imagenet': '#f47230', 'imagenet_v2': '#00b894'}   # validated categorical slots 1-3"""))

cells.append(md("## 1 · Part A outputs from Hugging Face\nLogits for the validation and test splits, labels, Part A's Duo temperatures, the Duo list and Part A's Duo metrics (for the check in step 2)."))
cells.append(code(r"""HF = dd.download([dd.SETTINGS[s]['dataset'] for s in RUN])
print(HF)"""))

cells.append(md("""## 2 · Run
Per Duo: fit every method on the validation split, score it on each test split, compute the oracles and the bootstrap.
Progress is printed per Duo. The check below compares our static Duo (released confidence) with Part A's metric files:
both columns should be ~0 (accuracy exactly 0)."""))
cells.append(code(r"""R = {}
for s in RUN:
    R[s] = dd.run_setting(s, HF, CACHE, RESULTS / s, duos=DUOS, n_boot=N_BOOT, force=FORCE)
    for t, chk in R[s]['check'].items():
        print(f'{t}: largest |static - Part A|: accuracy {chk["Δacc"].max():.2e} pp, AURC {chk["Δaurc"].max():.2e} pp')

def per_test(key):
    return {t: v for s in RUN for t, v in R[s][key].items()}
SUMMARY, CI = per_test('summary'), per_test('ci')
PER_DUO = pd.concat([R[s]['per_duo'] for s in RUN]); ORACLE = pd.concat([R[s]['oracle'] for s in RUN])
GROUPS = pd.concat([R[s]['groups'] for s in RUN]); LAM = pd.concat([R[s]['lam'].assign(setting=s) for s in RUN])"""))

cells.append(md(r"""## 3 · Oracle headroom
Mean over Duos. They see the test labels, so nothing can reach them; they show how much room each kind of change has.
* `acc_oracle_split`: an image counts as correct if *any* base share $a$ (51-point grid, static scale) predicts the true class.
  This bound is loose: it includes lucky flips no rule could learn.
* `aurc_opt_static`: AURC of the static Duo's predictions if every correct one were ranked above every wrong one;
  bounds any confidence score for those predictions, including per-image temperatures.
* `aurc_opt_oracle_split`: the same at the oracle split's predictions."""))
cells.append(code(r"""ref = PER_DUO[PER_DUO.method == dd.REF].set_index(['test', 'duo'])
o = ORACLE.set_index(['test', 'duo']).join(ref[['acc', 'nll', 'aurc']])
o['Δacc possible'] = o.acc_oracle_split - o.acc
o['ΔAURC possible (ranking)'] = o.aurc - o.aurc_opt_static
cols = ['disagree', 'acc_base', 'acc_sidekick', 'acc', 'acc_oracle_split', 'Δacc possible', 'nll', 'nll_oracle_split',
        'aurc', 'aurc_opt_static', 'aurc_opt_oracle_split', 'ΔAURC possible (ranking)']
display(o.groupby('test')[cols].mean().loc[TESTS].round(3))"""))

cells.append(md(r"""## 4 · Results
Mean over Duos. Δ = method − static Duo (max-prob confidence); `lo`/`hi` = paired-bootstrap 95% CI of the mean Δ.
`better/worse (sig)`: Duos with a lower/higher value (in brackets: those whose own 95% CI excludes 0).
`AURC headroom captured` = −ΔAURC ÷ the ranking headroom of step 3. Lower is better for NLL, ECE and AURC (ECE, AURC in %).
The first row is Part A's released confidence (the Duo's probability at the *base* model's predicted class)."""))
cells.append(code(r"""show = ['acc', 'nll', 'ece', 'aurc', 'auroc', 'sac98', 'Δnll', 'Δnll lo', 'Δnll hi', 'Δece', 'Δece lo', 'Δece hi',
        'Δaurc', 'Δaurc lo', 'Δaurc hi', 'aurc better/worse (sig)', 'AURC headroom captured (%)']
for t in TESTS:
    print(f'\n{LABEL[t]}  ({SUMMARY[t].shape[0]} methods, {PER_DUO[PER_DUO.test == t].duo.nunique()} Duos)')
    display(SUMMARY[t][show].round(3))"""))

cells.append(md("### Figure 1 · Change against the static Duo, mean over Duos with 95% CI\nLeft of the dashed line is better. "
                "Dots are the authors' metric code; the bars are our vectorised bootstrap. Both cap the "
                "NLL of a single image at 15.9, as scikit-learn's log_loss does. The authors' unregularised recipe gives many images a confidence of "
                "exactly 1, so its AURC depends slightly on how those ties are ordered."))
cells.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(15, 0.55 * len(FIG_METHODS) + 1.6), sharey=True)
y = np.arange(len(FIG_METHODS))
off = np.linspace(-0.22, 0.22, len(TESTS)) if len(TESTS) > 1 else [0]
for ax, (met, unit) in zip(axes, [('aurc', 'ΔAURC (pp)'), ('nll', 'ΔNLL'), ('ece', 'ΔECE (pp)')]):
    ax.axvline(0, color='#666666', lw=1, ls='--', zorder=0)
    for t, dy in zip(TESTS, off):
        s = SUMMARY[t].reindex(FIG_METHODS)
        ax.hlines(y + dy, s[f'Δ{met} lo'], s[f'Δ{met} hi'], color=COLOR[t], lw=2)      # bootstrap 95% CI
        ax.plot(s[f'Δ{met}'], y + dy, 'o', ms=6, color=COLOR[t], label=LABEL[t])
    ax.set_xlabel(unit); ax.grid(axis='x', color='#e5e5e5', lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].set_yticks(y, FIG_METHODS); axes[0].invert_yaxis()
fig.suptitle('Dynamic Duos against the static Asymmetric Duo (mean over Duos, paired bootstrap 95% CI)', x=0.01, ha='left')
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncol=len(TESTS), frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(FIGS / 'delta_forest.png', dpi=200, bbox_inches='tight'); plt.show()"""))

cells.append(md("### Figure 2 · ΔAURC per Duo\nCells: method − static Duo, AURC in percentage points; blue is better, orange worse. A dot marks a per-Duo 95% CI that excludes 0."))
cells.append(code(r"""from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('div', ['#257de0', '#f2f2f2', '#f47230'])
fig, axes = plt.subplots(len(TESTS), 1, figsize=(13, 0.42 * len(FIG_METHODS) * len(TESTS) + 1.5 * len(TESTS)), squeeze=False)
for ax, t in zip(axes[:, 0], TESTS):
    c = CI[t][(CI[t].metric == 'aurc') & CI[t].method.isin(FIG_METHODS)]
    duos = list(dict.fromkeys(c.duo))
    d = c.pivot(index='method', columns='duo', values='delta').reindex(index=FIG_METHODS, columns=duos)
    sig = c.assign(sig=(c.ci_low > 0) | (c.ci_high < 0)).pivot(index='method', columns='duo', values='sig').reindex(index=FIG_METHODS, columns=duos)
    lim = np.nanpercentile(np.abs(d.values), 95) or 1
    ax.imshow(d.values, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f'{d.values[i, j]:+.3f}' + (' •' if sig.values[i, j] else ''), ha='center', va='center', fontsize=7.5, color='#191919')
    ax.set_xticks(range(len(duos)), duos, rotation=30, ha='right', fontsize=8); ax.set_yticks(range(len(FIG_METHODS)), FIG_METHODS, fontsize=8)
    ax.set_title(f'{LABEL[t]}: ΔAURC (pp) per Duo', loc='left', fontsize=10)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / 'delta_aurc_per_duo.png', dpi=200, bbox_inches='tight'); plt.show()"""))

cells.append(md(r"""## 5 · Where does it act?
Gains can only come from changing confidences, and the oracle says changing *who to trust* barely matters. The table splits
the test images by whether base and sidekick predict the same class. `gap` = mean confidence − accuracy (positive =
overconfident). Mean over Duos."""))
cells.append(code(r"""g = GROUPS[GROUPS.method.isin([dd.REF] + FIG_METHODS)].assign(gap=lambda x: x.conf - x.acc)
tab = g.groupby(['test', 'group', 'method'])[['share', 'acc', 'conf', 'gap', 'nll']].mean().round(3)
for t in TESTS:
    print(LABEL[t]); display(tab.loc[t].reindex([dd.REF] + FIG_METHODS, level='method'))"""))

cells.append(md("### Figure 3 · Learned per-image temperature, selected Duo\nThe overall scale $s(x)/s_0$ the learned head gives each test image (1 = static Duo; below 1 = softer, less confident), for agreeing and disagreeing images."))
cells.append(code(r"""METHOD_FIG3 = 'both, summary, linear'
parts = {t: p for s in RUN for p in R[s]['parts'] if p['duo'] == SELECTED_DUO for t in dd.SETTINGS[s]['tests']}
fig, axes = plt.subplots(1, len(TESTS), figsize=(4.6 * len(TESTS), 3.4), squeeze=False, sharey=False)
for ax, t in zip(axes[0], TESTS):
    if t not in parts:
        ax.set_visible(False); continue
    w, agree = parts[t]['weights'][(t, METHOD_FIG3)], parts[t]['agree'][t]
    sc = w['scale'].astype(float)
    bins = np.linspace(np.percentile(sc, 0.5), np.percentile(sc, 99.5), 50)
    for m, lab, col in [(agree, 'models agree', '#257de0'), (~agree, 'models disagree', '#f47230')]:
        ax.hist(sc[m], bins=bins, density=True, histtype='step', lw=2, color=col, label=f'{lab} ({100 * m.mean():.0f}%)')
    ax.axvline(1, color='#666666', ls='--', lw=1)
    ax.set(title=LABEL[t], xlabel='s(x) / s0'); ax.legend(frameon=False, fontsize=8)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0, 0].set_ylabel('density')
fig.suptitle(f'{SELECTED_DUO}, {METHOD_FIG3}', x=0.01, ha='left')
fig.tight_layout(); fig.savefig(FIGS / f'learned_scale_{SELECTED_DUO}.png', dpi=200, bbox_inches='tight'); plt.show()"""))

cells.append(md(r"""## 6 · Two checks on the per-image scale
`scale, summary, linear` is the simplest method that helps. These checks ask what its gain depends on. **They were designed
after seeing the test results above**, so treat them as follow-up analysis.

1. **Is the sidekick needed for the gain?** `base alone + per-image scale` gives the base model on its own the same kind of
   head, $s(x) = \exp(h(x))/T$, with only its own 7 summary statistics as input (λ by the same CV). `base alone` uses one
   temperature. If the base with a per-image scale matches the Duo with one, the gain doesn't come from pairing.
2. **Is a *per-image* scale needed?** `static Duo, one retuned scale` multiplies all logits of all images by one constant,
   chosen for the lowest AURC on validation. Unlike the heads it is tuned directly for AURC, which makes it a strong control;
   its NLL and ECE suffer, since the constant is not chosen for calibration.

First table: means over Duos (a base model counts once per Duo it is in). Second table: Δ = first − second, with
paired-bootstrap 95% CIs; negative means that the first is better."""))
cells.append(code(r"""CHECKS = {s: dd.run_checks(R[s], s, HF, CACHE, RESULTS / s, force=FORCE) for s in RUN}
CHECK_MEANS = {t: v for s in RUN for t, v in CHECKS[s]['means'].items()}
CHECK_COMP = {t: v for s in RUN for t, v in CHECKS[s]['comparisons'].items()}
for t in TESTS:
    print(LABEL[t]); display(CHECK_MEANS[t].round(3)); display(CHECK_COMP[t].round(4))
print('Fitted on validation: base temperature and λ, and the retuned scale as a multiple of s0')
display(pd.concat([CHECKS[s]['fitted'] for s in RUN]).round(3))"""))

cells.append(md("### Figure 4 · AURC with and without the sidekick and the per-image scale\nMean over Duos, lower is better. The axes differ between test sets and don't start at 0."))
cells.append(code(r"""KIND = {dd.BASE: '#257de0', dd.BASE_SCALE: '#257de0', dd.REF: '#f47230', dd.GLOBAL: '#f47230', dd.DUO_SCALE: '#f47230'}
NAMES = [m.replace(dd.REF, 'static Duo') for m in dd.CHECK_ROWS]
fig, axes = plt.subplots(1, len(TESTS), figsize=(4.4 * len(TESTS) + 1.5, 3.3), squeeze=False, sharey=True)
for ax, t in zip(axes[0], TESTS):
    v = CHECK_MEANS[t].aurc.loc[dd.CHECK_ROWS]
    pad = 0.28 * (v.max() - v.min())
    for i, (m, x) in enumerate(v.items()):
        ax.plot(x, i, 'o', ms=8, color=KIND[m]); ax.annotate(f'{x:.3f}', (x, i), xytext=(8, 0), textcoords='offset points', va='center', fontsize=9, color='#191919')
    ax.set_xlim(v.min() - pad / 2, v.max() + pad); ax.set_ylim(len(v) - 0.5, -0.5)
    ax.set_title(LABEL[t], loc='left', fontsize=10); ax.set_xlabel('AURC (%)'); ax.grid(axis='x', color='#e5e5e5', lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0, 0].set_yticks(range(len(NAMES)), NAMES)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=8, color=c, label=l) for c, l in [('#257de0', 'base model alone'), ('#f47230', 'Duo')]],
           loc='upper right', ncol=2, frameon=False, fontsize=9)
fig.suptitle('Is the sidekick, or a per-image scale, needed for the gain?', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(FIGS / 'checks_aurc.png', dpi=200, bbox_inches='tight'); plt.show()"""))

cells.append(md("## 7 · Regularisation chosen by cross-validation\nCount of Duos per λ. A method whose λ goes to the top of the grid has been pulled back to the static Duo: the validation data gave no reason to move."))
cells.append(code(r"""for s in RUN:
    print(s); display(LAM[LAM.setting == s].groupby('method').lam.value_counts().unstack(fill_value=0))"""))

cells.append(md("""## 8 · Per-Duo tables
Full per-Duo metrics are in `results/<setting>/<test>/per_duo.csv` (bootstrap CIs in `per_duo_bootstrap_ci.csv`, oracles in
`oracle.csv`, agreement groups in `groups.csv`, the checks in `checks_*.csv`). AURC per Duo:"""))
cells.append(code(r"""for t in TESTS:
    p = PER_DUO[PER_DUO.test == t]
    print(LABEL[t]); display(p.pivot(index='duo', columns='method', values='aurc')[list(dict.fromkeys(p.method))].round(3))"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
out = Path(__file__).with_name('run_dynamic_duos.ipynb')
nbf.write(nb, out)
print('wrote', out)
