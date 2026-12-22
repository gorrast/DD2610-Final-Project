"""Dynamic Duos: per-image (adaptive) temperatures for the Asymmetric Duo, fitted on Part A's saved logits.

No forward passes: everything runs on the logits Part A saved on Hugging Face (partA/logits/).
Each method is fitted on the validation split only and scored once on each test split.

Static Duo (the authors' temperature_weighted Duo, Part A's fitted Duo temperatures T_L, T_S):
    z = wL0 zL + wS0 zS,  w0 = 1/(2T)
Written as scale x split (Erik's oracle notebook): s0 = wL0 + wS0 is *how sure*, a0 = wL0 / s0 is *who to trust*.

Dynamic Duo: z(x) = wL(x) zL + wS(x) zS. A small head maps per-image inputs to a residual. Its last layer
starts at zero, so every variant starts exactly at the static Duo, and a penalty lambda * mean(out^2)
(lambda by 5-fold CV NLL on the fitting split) pulls it back towards it.
Inputs are standardised (wide ones also scaled by sqrt(32/d)); full-batch Adam, 400 steps, lr 0.02.
    split : a(x) = sigmoid(logit(a0) + g(x)), s0 fixed                       (who to trust)
    scale : s(x) = s0 exp(h(x)), a0 fixed                                    (how sure)
    both  : wL(x) = wL0 exp(dL(x)), wS(x) = wS0 exp(dS(x))                    (two adaptive temperatures)
Inputs:
    agree   : whether the two models predict the same class (one-hot), i.e. a lookup table with one
              temperature (scale) or one pair of temperatures (both) for agreeing and for disagreeing images
    summary : 18 per-image statistics: 7 of each model's scaled logits (gaps from the top logit to the 2nd-5th,
              max logit, max prob, entropy) and 4 of the pair (agreement, cross-probabilities, KL)
    full    : both models' full scaled logit vectors
Reference: the authors' original_code/evaluate/3dy_duo_temp_scale.py recipe (softplus(Linear) temperatures,
bias 1, LBFGS, no regularisation), fed with the concatenated raw logits instead of penultimate features.

Oracles (from Erik's kaggle_dynamic_duo_oracle.ipynb; they see the test labels, so they are upper bounds):
    oracle split    : per image, the best base share a on a 51-point grid at the static scale s0
    optimal ranking : every correct prediction ranked above every wrong one (best possible AURC)

Uncertainty: 1 - max Duo probability, except the 'released conf' row, which is the authors' released score
(1 - Duo probability at the base model's predicted class). Error bars: paired bootstrap over test images.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'original_code'))
from utils.uncertainty_metrics import compute_metrics, compute_risk_coverage_metrics  # noqa: E402  (authors' code)

HF_REPO = 'dd2610-asymmetric-duos/DD2610'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
SEEDS = [0, 1, 2]                 # MLP heads only; linear heads start from zero and are deterministic
TOPK, STEPS, LR, HIDDEN = 5, 400, 0.02, 32
D_WIDE = 32                       # inputs wider than this are scaled by sqrt(D_WIDE/d) (full logits), see fit()
OUT_MAX = 10.0                    # safety clamp on the head output (log temperature change); never reached when stable
GATE_GRID = 51                    # oracle split: a = 0, 0.02, ..., 1
BOOT_CHUNK = 100                  # bootstrap resamples per GPU batch
METRICS = ['acc', 'nll', 'ece', 'aurc', 'auroc', 'sac98']

STATIC_RELEASED = 'static (Part A, released conf)'
REF = 'static (max-prob conf)'
AUTHORS_3DY = '3dy recipe on raw logits (authors, unregularised)'
# (name, kind, inputs, hidden units)
METHODS = [('scale, agree/disagree', 'scale', 'agree', 0),
           ('both, agree/disagree', 'both', 'agree', 0),
           ('split, summary, linear', 'split', 'summary', 0),
           ('scale, summary, linear', 'scale', 'summary', 0),
           ('both, summary, linear', 'both', 'summary', 0),
           ('both, summary, MLP', 'both', 'summary', HIDDEN),
           ('scale, full logits, linear', 'scale', 'full', 0),
           ('both, full logits, linear (regularised 3dy)', 'both', 'full', 0)]

# setting -> dataset whose val split is fitted on, and test name -> split. ImageNetV2 is ImageNet's ood_test.
SETTINGS = {'caltech256': dict(dataset='caltech256', tests={'caltech256': 'test'}),
            'imagenet': dict(dataset='imagenet', tests={'imagenet': 'test', 'imagenet_v2': 'ood_test'})}
PARTA_RESULT = {'caltech256': 'caltech256', 'imagenet': 'imagenet', 'imagenet_v2': 'imagenet_ood'}  # Part A file names


# ---------------------------------------------------------------- data
def download(datasets, splits=('val', 'test', 'ood_test')):
    """Part A's logits, labels, Duo temperatures, Duo list and Duo metrics from Hugging Face; returns .../partA."""
    from huggingface_hub import snapshot_download
    pats = ['partA/evaluation/configs/duos.csv']
    for ds in datasets:
        pats += [f'partA/logits/*/{ds}_{s}.csv' for s in splits]
        pats += [f'partA/evaluation/y-prediction/{ds}/*/point_prediction.csv',
                 f'partA/evaluation/checkpoints/{ds}/temperature_duo.csv',
                 f'partA/evaluation/evaluation/eval_res/evaluation_duo_{ds}*.csv']
    return Path(snapshot_download(HF_REPO, repo_type='dataset', allow_patterns=pats)) / 'partA'


def _read_csv(path):
    try:
        return pd.read_csv(path, engine='pyarrow').values
    except ImportError:
        return pd.read_csv(path).values


def load_logits(hf, cache, model, ds, split):
    """One model's logits for one split, as a CPU float32 tensor; cached as .pt after the first CSV read."""
    c = Path(cache) / f'{model}__{ds}_{split}.pt'
    if c.exists():
        return torch.load(c)
    z = torch.tensor(_read_csv(hf / 'logits' / model / f'{ds}_{split}.csv'), dtype=torch.float32)
    c.parent.mkdir(parents=True, exist_ok=True)
    torch.save(z, c)
    return z


def load_labels(hf, ds, split):
    return torch.tensor(pd.read_csv(hf / f'evaluation/y-prediction/{ds}/{split}/point_prediction.csv')['target'].values)


def duo_name(key):
    return ('vit' if key[0].startswith('vit') else 'convnext') + '+' + key[1].split('.')[0]


# ---------------------------------------------------------------- features
def agree_features(zL, zS, TL, TS):
    a = (zL.argmax(1) == zS.argmax(1)).float()[:, None]
    return torch.cat([a, 1 - a], 1)


def summary_features(zL, zS, TL, TS):
    out, probs = [], []
    for z, T in [(zL, TL), (zS, TS)]:
        zz = z / T
        p = zz.softmax(1); probs.append(p)
        top = zz.topk(TOPK, 1).values
        out += [top[:, 1:] - top[:, :1], top[:, :1], p.max(1, keepdim=True).values,
                -(p * p.clamp_min(1e-12).log()).sum(1, keepdim=True)]
    pL, pS = probs
    iL, iS = zL.argmax(1, keepdim=True), zS.argmax(1, keepdim=True)
    out += [(iL == iS).float(), pL.gather(1, iS), pS.gather(1, iL),
            (pL * (pL.clamp_min(1e-12).log() - pS.clamp_min(1e-12).log())).sum(1, keepdim=True)]
    return torch.cat(out, 1)


def full_features(zL, zS, TL, TS):
    return torch.cat([zL / TL, zS / TS], 1)


FEATURES = {'agree': agree_features, 'summary': summary_features, 'full': full_features}


# ---------------------------------------------------------------- heads
class Head(nn.Module):
    def __init__(self, d, k, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, k)) if hidden else nn.Linear(d, k)
        last = self.net[-1] if hidden else self.net
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)

    def forward(self, f):
        return self.net(f)


def duo_weights(kind, out, wL0, wS0):
    """Per-image weights (wL, wS) of the two models' raw logits, from the head output."""
    s0, a0 = wL0 + wS0, wL0 / (wL0 + wS0)
    out = out.clamp(-OUT_MAX, OUT_MAX)
    if kind == 'split':
        a = torch.sigmoid(np.log(a0 / (1 - a0)) + out[:, 0])
        return s0 * a, s0 * (1 - a)
    if kind == 'scale':
        s = s0 * out[:, 0].exp()
        return s * a0, s * (1 - a0)
    return wL0 * out[:, 0].exp(), wS0 * out[:, 1].exp()


def combine(wL, wS, zL, zS):
    return wL[:, None] * zL + wS[:, None] * zS


def fit(kind, hidden, lam, f, zL, zS, y, wL0, wS0, seed=0):
    """Fit one residual head by full-batch Adam; returns apply(f, zL, zS) -> (logits, wL, wS)."""
    torch.manual_seed(seed)
    # Standardise; wide inputs are also scaled by sqrt(D_WIDE/d), so that the first Adam steps move the output about as
    # much as for the summary input. Without it the full-logit heads diverge on ImageNet (2000 inputs, exp(out) explodes).
    mu, sd = f.mean(0), (f.std(0) + 1e-6) * max(1.0, (f.shape[1] / D_WIDE) ** 0.5)
    head = Head(f.shape[1], 2 if kind == 'both' else 1, hidden).to(f.device)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    fn = (f - mu) / sd
    for _ in range(STEPS):
        out = head(fn)
        loss = F.cross_entropy(combine(*duo_weights(kind, out, wL0, wS0), zL, zS), y) + lam * out.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval()

    @torch.no_grad()
    def apply(ff, l, s):
        wL, wS = duo_weights(kind, head((ff - mu) / sd), wL0, wS0)
        return combine(wL, wS, l, s), wL, wS
    return apply


def cv_lambda(kind, hidden, f, zL, zS, y, wL0, wS0, folds=5):
    """Lambda with the lowest 5-fold CV NLL on the fitting split."""
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(123)).to(f.device)
    parts = perm.chunk(folds)
    scores = {}
    for lam in LAMBDAS:
        nll = 0.
        for i in range(folds):
            te = parts[i]; tr = torch.cat([p for j, p in enumerate(parts) if j != i])
            apply = fit(kind, hidden, lam, f[tr], zL[tr], zS[tr], y[tr], wL0, wS0)
            nll += F.cross_entropy(apply(f[te], zL[te], zS[te])[0], y[te], reduction='sum').item()
        scores[lam] = nll / len(y) if np.isfinite(nll) else float('inf')    # a diverged fit never wins
    return min(scores, key=scores.get), scores


def fit_3dy(zLv, zSv, yv):
    """The authors' 3dy recipe (concat mode, LBFGS) with the raw logits as input; returns apply(zL, zS)."""
    d = zLv.shape[1] + zSv.shape[1]
    hl, hs = nn.Linear(d, 1).to(zLv.device), nn.Linear(d, 1).to(zLv.device)
    for h in (hl, hs):
        nn.init.zeros_(h.weight); nn.init.constant_(h.bias, 1.0)
    opt = torch.optim.LBFGS(list(hl.parameters()) + list(hs.parameters()), lr=0.5, max_iter=20, line_search_fn='strong_wolfe')

    def weights(l, s):
        fc = torch.cat([l, s], 1)
        return 1 / F.softplus(hl(fc)).squeeze(1), 1 / F.softplus(hs(fc)).squeeze(1)

    def closure():
        opt.zero_grad()
        loss = sum(F.cross_entropy(combine(*weights(zLv[i:i + 128], zSv[i:i + 128]), zLv[i:i + 128], zSv[i:i + 128]),
                                   yv[i:i + 128]) for i in range(0, len(yv), 128))
        loss.backward(); return loss
    opt.step(closure)

    @torch.no_grad()
    def apply(l, s):
        wL, wS = weights(l, s)
        return torch.nan_to_num(combine(wL, wS, l, s), nan=0.0, posinf=50.0, neginf=-50.0), wL, wS
    return apply


# ---------------------------------------------------------------- metrics
def point_metrics(logits, y, unc=None):
    """The authors' compute_metrics; uncertainty defaults to 1 - max probability."""
    p = logits.softmax(1).cpu(); yy = y.cpu()
    u = (1 - p.max(1).values) if unc is None else unc.cpu()
    m = compute_metrics(p, p.argmax(1), yy, u, p.shape[1])
    return dict(acc=100 * m['Acc'], nll=m['NLL'], ece=100 * m['ECE'], aurc=100 * m['AURC'],
                auroc=100 * m['CP_AUROC'], sac98=100 * m['SAC@98'])


def boot_metrics(logits, y, idx, unc=None):
    """NLL, ECE (15 bins, as the authors') and AURC on every bootstrap resample; idx is a B x n CPU tensor."""
    lp = logits.log_softmax(1)
    conf, pred = lp.max(1)
    conf = conf.exp()
    unc = (1 - conf) if unc is None else unc.to(logits.device)
    correct = (pred == y).float()
    nll_i = -lp.gather(1, y[:, None]).squeeze(1)
    n = idx.shape[1]
    out = {'nll': [], 'ece': [], 'aurc': []}
    for i in range(0, len(idx), BOOT_CHUNK):
        ix = idx[i:i + BOOT_CHUNK].to(logits.device)
        out['nll'].append(nll_i[ix].mean(1))
        c, a = conf[ix], correct[ix]
        bins = ((c * 15).ceil().clamp(1, 15) - 1).long()        # (lower, upper] bins as compute_ece
        B = len(ix)
        sc = torch.zeros(B, 15, device=c.device).scatter_add_(1, bins, c)
        sa = torch.zeros(B, 15, device=c.device).scatter_add_(1, bins, a)
        out['ece'].append(100 * ((sc - sa).abs() / n).sum(1))
        order = unc[ix].argsort(dim=1, stable=True)
        err = 1 - a.gather(1, order)
        out['aurc'].append(100 * (err.cumsum(1) / torch.arange(1, n + 1, device=c.device)).mean(1))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def group_stats(logits, y, agree):
    """Share, accuracy, mean confidence and NLL on the images where the two models agree / disagree."""
    lp = logits.log_softmax(1)
    conf, pred = lp.max(1)
    rows = []
    for g, m in [('agree', agree), ('disagree', ~agree)]:
        if m.any():
            rows.append(dict(group=g, share=100 * m.float().mean().item(), acc=100 * (pred[m] == y[m]).float().mean().item(),
                             conf=100 * conf[m].exp().mean().item(), nll=-lp[m].gather(1, y[m, None]).mean().item()))
    return rows


# ---------------------------------------------------------------- oracles (Erik's notebook)
def optimal_aurc(correct):
    """AURC (%) when every correct prediction is ranked above every wrong one."""
    c = np.asarray(correct, dtype=int)
    return 100 * compute_risk_coverage_metrics(c, np.ones_like(c), 1 - c)[0]


@torch.no_grad()
def oracle_split(zL, zS, y, s, chunk=1024):
    """Per image, over a in the grid at scale s: whether any a is correct, and the best log-prob of the true class."""
    A = torch.linspace(0, 1, GATE_GRID, device=zL.device)[:, None, None]
    any_ok, best_lp = [], []
    for i in range(0, len(y), chunk):
        z = s * (A * zL[i:i + chunk] + (1 - A) * zS[i:i + chunk])
        t = y[i:i + chunk]
        lp = z.log_softmax(-1).gather(-1, t[None, :, None].expand(GATE_GRID, -1, 1)).squeeze(-1)
        any_ok.append((z.argmax(-1) == t).any(0)); best_lp.append(lp.max(0).values)
    return torch.cat(any_ok).cpu(), torch.cat(best_lp).cpu()


# ---------------------------------------------------------------- one Duo
def run_duo(key, TL, TS, fit_data, tests, boot_idx, methods=METHODS, include_3dy=True, log=print):
    """Fit every method on the fitting split and score it on every test split.

    fit_data = (y, zL, zS) on the fitting split; tests = {test: (y, zL, zS)} (CPU tensors).
    Returns a dict of plain lists/arrays (picklable)."""
    name = duo_name(key)
    wL0, wS0 = 1 / (2 * TL), 1 / (2 * TS)
    yv, zLv, zSv = (t.to(DEV) for t in fit_data)
    res = dict(duo=name, key=key, rows=[], boot={}, lam=[], oracle=[], groups=[], weights={}, agree={})

    fitted = {}                                                    # method -> list of apply functions
    if include_3dy:
        fitted[AUTHORS_3DY] = ('3dy', None, [fit_3dy(zLv, zSv, yv)])
    for method, kind, inp, hidden in methods:
        fv = FEATURES[inp](zLv, zSv, TL, TS)
        lam, sc = cv_lambda(kind, hidden, fv, zLv, zSv, yv, wL0, wS0)
        fitted[method] = (kind, inp, [fit(kind, hidden, lam, fv, zLv, zSv, yv, wL0, wS0, seed=s)
                                      for s in (SEEDS if hidden else [0])])
        res['lam'].append(dict(duo=name, method=method, lam=lam, **{f'cv_nll@{l:g}': v for l, v in sc.items()}))
    del zLv, zSv

    for test, (y_cpu, zL_cpu, zS_cpu) in tests.items():
        yt, zLt, zSt = y_cpu.to(DEV), zL_cpu.to(DEV), zS_cpu.to(DEV)
        idx = boot_idx[test]
        agree = zLt.argmax(1) == zSt.argmax(1)

        def record(method, logits_list, unc=None, w=None):
            pms = [point_metrics(l, yt, unc) for l in logits_list]
            res['rows'].append(dict(duo=name, test=test, method=method,
                                    **{k: float(np.mean([m[k] for m in pms])) for k in pms[0]}))
            bms = [boot_metrics(l, yt, idx, unc) for l in logits_list]
            res['boot'][(test, method)] = {k: np.mean([b[k] for b in bms], 0) for k in bms[0]}
            for g in group_stats(logits_list[0], yt, agree):
                res['groups'].append(dict(duo=name, test=test, method=method, **g))
            if w is not None:                                     # per-image scale ratio s(x)/s0 and base share a(x)
                wL, wS = w
                res['weights'][(test, method)] = dict(scale=((wL + wS) / (wL0 + wS0)).half().cpu().numpy(),
                                                      share=(wL / (wL + wS)).half().cpu().numpy())

        zstat = wL0 * zLt + wS0 * zSt
        released = 1 - zstat.softmax(1).gather(1, zLt.argmax(1, keepdim=True)).squeeze(1)
        record(STATIC_RELEASED, [zstat], released)
        record(REF, [zstat])
        res['agree'][test] = agree.cpu().numpy()

        # oracles
        ok, best_lp = oracle_split(zLt, zSt, yt, wL0 + wS0)
        static_ok = (zstat.argmax(1) == yt).cpu().numpy()
        res['oracle'].append(dict(duo=name, test=test, a0=wL0 / (wL0 + wS0), disagree=100 * (~agree).float().mean().item(),
                                  acc_base=100 * (zLt.argmax(1) == yt).float().mean().item(),
                                  acc_sidekick=100 * (zSt.argmax(1) == yt).float().mean().item(),
                                  acc_oracle_split=100 * ok.float().mean().item(), nll_oracle_split=-best_lp.mean().item(),
                                  aurc_opt_static=optimal_aurc(static_ok), aurc_opt_oracle_split=optimal_aurc(ok.numpy())))

        for method, (kind, inp, applies) in fitted.items():
            if kind == '3dy':
                outs = [a(zLt, zSt) for a in applies]
            else:
                ft = FEATURES[inp](zLt, zSt, TL, TS)
                outs = [a(ft, zLt, zSt) for a in applies]
                del ft
            record(method, [o[0] for o in outs], w=(outs[0][1], outs[0][2]))
            del outs
        del yt, zLt, zSt, zstat
        if DEV == 'cuda':
            torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------- one setting
def run_setting(setting, hf, cache, out_dir, duos=None, n_boot=1000, methods=METHODS, include_3dy=True,
                force=False, log=print):
    """Run every Duo of one setting (resumable: one pickle per Duo in out_dir/parts/); returns the combined results."""
    cfg = SETTINGS[setting]; ds = cfg['dataset']
    out_dir = Path(out_dir); (out_dir / 'parts').mkdir(parents=True, exist_ok=True)
    duo_df = pd.read_csv(hf / 'evaluation/configs/duos.csv')
    TD = pd.read_csv(hf / f'evaluation/checkpoints/{ds}/temperature_duo.csv').set_index(['model_large', 'model_small'])
    keys = [(d.model_large, d.model_small) for d in duo_df.itertuples()]
    if duos is not None:
        keys = [k for k in keys if duo_name(k) in duos]
    models = list(dict.fromkeys([m for k in keys for m in k]))

    t0 = time.time()
    y_fit = load_labels(hf, ds, 'val')
    Z_fit = {m: load_logits(hf, cache, m, ds, 'val') for m in models}
    Y = {t: load_labels(hf, ds, s) for t, s in cfg['tests'].items()}
    Z = {t: {m: load_logits(hf, cache, m, ds, s) for m in models} for t, s in cfg['tests'].items()}
    log(f'{setting}: loaded in {time.time() - t0:.0f}s; fit on {ds} val ({len(y_fit)} images), '
        + ', '.join(f'{t} {len(y)}' for t, y in Y.items()) + f', {Z_fit[models[0]].shape[1]} classes, device {DEV}')
    boot_idx = {t: torch.randint(0, len(y), (n_boot, len(y)), generator=torch.Generator().manual_seed(0)) for t, y in Y.items()}

    parts = []
    for key in keys:
        name = duo_name(key)
        part = out_dir / 'parts' / f'{name}.pkl'
        if part.exists() and not force:
            with open(part, 'rb') as fh:
                parts.append(pickle.load(fh))
            log(f'  {name}: loaded from {part.name}')
            continue
        t1 = time.time()
        T = TD.loc[key]
        r = run_duo(key, float(T.temperature_large), float(T.temperature_small), (y_fit, Z_fit[key[0]], Z_fit[key[1]]),
                    {t: (Y[t], Z[t][key[0]], Z[t][key[1]]) for t in Y}, boot_idx, methods, include_3dy, log)
        with open(part, 'wb') as fh:
            pickle.dump(r, fh)
        parts.append(r)
        log(f'  {name}: done in {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)')
    return combine_parts(parts, hf, out_dir, list(cfg['tests']))


def combine_parts(parts, hf, out_dir, tests):
    """Tables per test split, written to out_dir/<test>/; the static Duo is checked against Part A's metric files."""
    out_dir = Path(out_dir)
    rows = pd.DataFrame([r for p in parts for r in p['rows']])
    oracle = pd.DataFrame([r for p in parts for r in p['oracle']])
    groups = pd.DataFrame([r for p in parts for r in p['groups']])
    lam = pd.DataFrame([r for p in parts for r in p['lam']])
    lam.to_csv(out_dir / 'lambda_cv.csv', index=False)
    names = [p['duo'] for p in parts]
    result = dict(per_duo=rows, oracle=oracle, groups=groups, lam=lam, parts=parts, summary={}, ci={}, check={})
    for test in tests:
        d = out_dir / test; d.mkdir(exist_ok=True)
        r = rows[rows.test == test]
        r.to_csv(d / 'per_duo.csv', index=False)
        oracle[oracle.test == test].to_csv(d / 'oracle.csv', index=False)
        groups[groups.test == test].to_csv(d / 'groups.csv', index=False)
        boot = {(p['duo'], m): v for p in parts for (t, m), v in p['boot'].items() if t == test}
        summary, ci = summarise(r, boot, oracle[oracle.test == test], names)
        summary.to_csv(d / 'summary.csv'); ci.to_csv(d / 'per_duo_bootstrap_ci.csv', index=False)
        result['summary'][test], result['ci'][test] = summary, ci
        # static Duo (released confidence) against Part A's evaluation_duo_<result>.csv
        f = hf / f'evaluation/evaluation/eval_res/evaluation_duo_{PARTA_RESULT[test]}.csv'
        if f.exists():
            pa = pd.read_csv(f).query("mode == 'temperature_weighted' and uncertainty_type == 'softmax_response'")
            pa = pa.assign(duo=[duo_name(k) for k in zip(pa.model_large, pa.model_small)]).set_index('duo')
            mine = r[r.method == STATIC_RELEASED].set_index('duo')
            result['check'][test] = pd.DataFrame({'Δacc': (mine.acc - 100 * pa.Acc).abs(),
                                                  'Δaurc': (mine.aurc - 100 * pa.AURC).abs()}).dropna()
    return result


def summarise(r, boot, oracle, names, ref=REF):
    """Mean over Duos, Δ against ref with a paired-bootstrap 95% CI of the mean Δ, and per-Duo CIs."""
    order = list(dict.fromkeys(r.method))
    names = [n for n in names if n in set(r.duo)]
    refm = r[r.method == ref].set_index('duo').loc[names]
    headroom = (refm.aurc - oracle.set_index('duo').loc[names].aurc_opt_static).mean()
    ci_rows, out = [], []
    for m in order:
        rm = r[r.method == m].set_index('duo').loc[names]
        s = dict(method=m, **rm[METRICS].mean().to_dict())
        for met in ['nll', 'ece', 'aurc']:
            delta = np.stack([boot[(n, m)][met] - boot[(n, ref)][met] for n in names])      # duos x B
            point = (rm[met] - refm[met]).values
            lo, hi = np.percentile(delta, [2.5, 97.5], axis=1)
            mlo, mhi = np.percentile(delta.mean(0), [2.5, 97.5])
            s.update({f'Δ{met}': point.mean(), f'Δ{met} lo': mlo, f'Δ{met} hi': mhi,
                      f'{met} better/worse (sig)': f'{int((point < 0).sum())}/{int((point > 0).sum())} '
                                                   f'({int((hi < 0).sum())}/{int((lo > 0).sum())})'})
            ci_rows += [dict(method=m, duo=n, metric=met, delta=p_, ci_low=l_, ci_high=h_)
                        for n, p_, l_, h_ in zip(names, point, lo, hi)]
        s['AURC headroom captured (%)'] = -100 * s['Δaurc'] / headroom
        out.append(s)
    return pd.DataFrame(out).set_index('method'), pd.DataFrame(ci_rows)
