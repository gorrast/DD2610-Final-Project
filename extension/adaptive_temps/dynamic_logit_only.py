"""Logit-only Dynamic Duos: per-image (adaptive) temperatures from Part A's saved logits.

Every method is fitted on the validation split only and scored once on the test split.
Static weights w0 = 1/(2T) are Part A's fitted Duo temperatures (the authors' temperature_weighted Duo).

Residual Dynamic Duo, z(x) = wL(x) zL + wS(x) zS. The head's last layer is zero-initialised, so every
variant starts exactly at the static Duo:
  split : a(x) = sigmoid(logit(a0) + g(x)), overall scale s0 fixed        (who to trust)
  scale : s(x) = s0 exp(h(x)), split a0 fixed                            (how sure)
  both  : wL = wL0 exp(dL(x)), wS = wS0 exp(dS(x))                        (two adaptive temperatures)
Inputs:
  summary : a few per-image statistics of each model's scaled logits (top-k gaps, max prob, entropy,
            agreement, cross-probabilities, KL)
  full    : both models' full scaled logit vectors, as the authors' 3dy script uses penultimate features
Regularisation: lambda * mean(head output^2), lambda picked by 5-fold CV NLL on validation.

Reference: the authors' recipe, original_code/evaluate/3dy_duo_temp_scale.py (softplus(Linear) temperatures,
bias 1, LBFGS, no regularisation), fed with the concatenated raw logits.

Uncertainty: 1 - max Duo probability for every method except the first row, which is Part A's released score.
Error bars: paired bootstrap over test images (the same resamples for every Duo and method).

Usage: python dynamic_logit_only.py [dataset] [out_dir]
"""
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'original_code'))

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import snapshot_download
from utils.uncertainty_metrics import compute_metrics

DATASET = sys.argv[1] if len(sys.argv) > 1 else 'caltech256'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / 'results' / DATASET
OUT.mkdir(parents=True, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
HF_REPO = 'dd2610-asymmetric-duos/DD2610'
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
SEEDS = [0, 1, 2]          # MLP heads only; linear heads start from zero and are deterministic
TOPK, STEPS, LR, HIDDEN = 5, 400, 0.02, 32
N_BOOT = 1000
# (name, kind, inputs, hidden units)
VARIANTS = [('split, summary, linear', 'split', 'summary', 0),
            ('scale, summary, linear', 'scale', 'summary', 0),
            ('both, summary, linear', 'both', 'summary', 0),
            ('both, summary, MLP', 'both', 'summary', HIDDEN),
            ('scale, full logits, linear', 'scale', 'full', 0),
            ('both, full logits, linear (regularised 3dy)', 'both', 'full', 0)]
REF = 'static (max-prob conf)'

HF = Path(snapshot_download(HF_REPO, repo_type='dataset', allow_patterns=[
    f'partA/logits/*/{DATASET}_*.csv', f'partA/evaluation/y-prediction/{DATASET}/*/point_prediction.csv',
    f'partA/evaluation/checkpoints/{DATASET}/temperature_duo.csv', 'partA/evaluation/configs/duos.csv'])) / 'partA'
duos = pd.read_csv(HF / 'evaluation/configs/duos.csv')
TD = pd.read_csv(HF / f'evaluation/checkpoints/{DATASET}/temperature_duo.csv').set_index(['model_large', 'model_small'])
MODELS = list(dict.fromkeys([*duos.model_large, *duos.model_small]))
Y = {s: torch.tensor(pd.read_csv(HF / f'evaluation/y-prediction/{DATASET}/{s}/point_prediction.csv')['target'].values, device=DEV)
     for s in ['val', 'test']}
Z = {s: {m: torch.tensor(pd.read_csv(HF / f'logits/{m}/{DATASET}_{s}.csv').values, dtype=torch.float32, device=DEV)
         for m in MODELS} for s in ['val', 'test']}
print(f'{DATASET} on {DEV}: val {len(Y["val"])}, test {len(Y["test"])}, classes {Z["val"][MODELS[0]].shape[1]}', flush=True)


# ---------------------------------------------------------------- features and heads
def summary_features(zL, zS, TL, TS):
    out, probs = [], []
    for z, T in [(zL, TL), (zS, TS)]:
        zz = z / T
        p = zz.softmax(1); probs.append(p)
        top = zz.topk(TOPK, 1).values
        out += [top - top[:, :1], top[:, :1], p.max(1, keepdim=True).values,
                -(p * p.clamp_min(1e-12).log()).sum(1, keepdim=True)]
    pL, pS = probs
    iL, iS = zL.argmax(1, keepdim=True), zS.argmax(1, keepdim=True)
    out += [(iL == iS).float(), pL.gather(1, iS), pS.gather(1, iL),
            (pL * (pL.clamp_min(1e-12).log() - pS.clamp_min(1e-12).log())).sum(1, keepdim=True)]
    return torch.cat(out, 1)


def full_features(zL, zS, TL, TS):
    return torch.cat([zL / TL, zS / TS], 1)


class Head(nn.Module):
    def __init__(self, d, k, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, k)) if hidden else nn.Linear(d, k)
        last = self.net[-1] if hidden else self.net
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)

    def forward(self, f):
        return self.net(f)


def duo_logits(kind, out, zL, zS, wL0, wS0):
    s0, a0 = wL0 + wS0, wL0 / (wL0 + wS0)
    if kind == 'split':
        a = torch.sigmoid(np.log(a0 / (1 - a0)) + out[:, :1])
        return s0 * (a * zL + (1 - a) * zS)
    if kind == 'scale':
        return s0 * out[:, :1].exp() * (a0 * zL + (1 - a0) * zS)
    return wL0 * out[:, :1].exp() * zL + wS0 * out[:, 1:2].exp() * zS


def fit(kind, hidden, lam, f, zL, zS, y, wL0, wS0, seed):
    torch.manual_seed(seed)
    mu, sd = f.mean(0), f.std(0) + 1e-6
    head = Head(f.shape[1], 2 if kind == 'both' else 1, hidden).to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    fn = (f - mu) / sd
    for _ in range(STEPS):
        out = head(fn)
        loss = F.cross_entropy(duo_logits(kind, out, zL, zS, wL0, wS0), y) + lam * out.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    return lambda ff, l, s: duo_logits(kind, head((ff - mu) / sd), l, s, wL0, wS0).detach()


def cv_lambda(kind, hidden, f, zL, zS, y, wL0, wS0, folds=5):
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(123)).to(DEV)
    parts = perm.chunk(folds)
    scores = {}
    for lam in LAMBDAS:
        nll = 0.
        for i in range(folds):
            te = parts[i]; tr = torch.cat([p for j, p in enumerate(parts) if j != i])
            pred = fit(kind, hidden, lam, f[tr], zL[tr], zS[tr], y[tr], wL0, wS0, seed=0)
            nll += F.cross_entropy(pred(f[te], zL[te], zS[te]), y[te], reduction='sum').item()
        scores[lam] = nll / len(y)
    return min(scores, key=scores.get), scores


def fit_3dy(zLv, zSv, yv):
    """The authors' 3dy recipe (concat mode, LBFGS) with the raw logits as input features."""
    d = zLv.shape[1] + zSv.shape[1]
    hl, hs = nn.Linear(d, 1).to(DEV), nn.Linear(d, 1).to(DEV)
    for h in (hl, hs):
        nn.init.zeros_(h.weight); nn.init.constant_(h.bias, 1.0)
    opt = torch.optim.LBFGS(list(hl.parameters()) + list(hs.parameters()), lr=0.5, max_iter=20, line_search_fn='strong_wolfe')

    def fwd(l, s):
        fc = torch.cat([l, s], 1)
        return l / F.softplus(hl(fc)) + s / F.softplus(hs(fc))

    def closure():
        opt.zero_grad()
        loss = sum(F.cross_entropy(fwd(zLv[i:i + 128], zSv[i:i + 128]), yv[i:i + 128]) for i in range(0, len(yv), 128))
        loss.backward(); return loss
    opt.step(closure)
    return lambda l, s: torch.nan_to_num(fwd(l, s).detach(), nan=0.0, posinf=50.0, neginf=-50.0)


# ---------------------------------------------------------------- metrics and bootstrap
def point_metrics(logits, y, unc=None):
    p = logits.softmax(1).cpu(); yy = y.cpu()
    u = (1 - p.max(1).values) if unc is None else unc.cpu()
    m = compute_metrics(p, p.argmax(1), yy, u, p.shape[1])
    return dict(acc=100 * m['Acc'], nll=m['NLL'], ece=100 * m['ECE'], aurc=100 * m['AURC'],
                auroc=100 * m['CP_AUROC'], sac98=100 * m['SAC@98'])


def boot_metrics(logits, y, idx, unc=None):
    """NLL, ECE (15 bins, as the authors') and AURC on every bootstrap resample; idx is B x n."""
    lp = logits.log_softmax(1)
    p = lp.exp()
    conf, pred = p.max(1)
    unc = (1 - conf) if unc is None else unc
    correct = (pred == y).float()
    nll_i = -lp.gather(1, y[:, None]).squeeze(1)
    out = {'nll': nll_i[idx].mean(1)}
    c, a = conf[idx], correct[idx]
    bins = ((c * 15).ceil().clamp(1, 15) - 1).long()           # (lower, upper] bins as compute_ece
    B, n = idx.shape
    cnt = torch.zeros(B, 15, device=DEV).scatter_add_(1, bins, torch.ones_like(c))
    sc = torch.zeros(B, 15, device=DEV).scatter_add_(1, bins, c)
    sa = torch.zeros(B, 15, device=DEV).scatter_add_(1, bins, a)
    out['ece'] = 100 * ((sc - sa).abs() / n).sum(1)
    order = unc[idx].argsort(dim=1, stable=True)
    err = 1 - a.gather(1, order)
    out['aurc'] = 100 * (err.cumsum(1) / torch.arange(1, n + 1, device=DEV)).mean(1)
    return {k: v.cpu().numpy() for k, v in out.items()}


# ---------------------------------------------------------------- run
n_test = len(Y['test'])
IDX = torch.randint(0, n_test, (N_BOOT, n_test), generator=torch.Generator().manual_seed(0)).to(DEV)
rows, chosen, BOOT = [], [], {}
t0 = time.time()
for d in duos.itertuples():
    key = (d.model_large, d.model_small)
    T = TD.loc[key]; TL, TS = float(T.temperature_large), float(T.temperature_small)
    wL0, wS0 = 1 / (2 * TL), 1 / (2 * TS)
    zLv, zSv, zLt, zSt = Z['val'][key[0]], Z['val'][key[1]], Z['test'][key[0]], Z['test'][key[1]]
    yv, yt = Y['val'], Y['test']
    feats = {'summary': (summary_features(zLv, zSv, TL, TS), summary_features(zLt, zSt, TL, TS)),
             'full': (full_features(zLv, zSv, TL, TS), full_features(zLt, zSt, TL, TS))}
    name = ('vit' if key[0].startswith('vit') else 'convnext') + '+' + key[1].split('.')[0]

    def record(method, logits_list, unc=None):
        pms = [point_metrics(l, yt, unc) for l in logits_list]
        rows.append(dict(duo=name, method=method, **{k: float(np.mean([m[k] for m in pms])) for k in pms[0]}))
        ident = boot_metrics(logits_list[0], yt, torch.arange(n_test, device=DEV)[None], unc)   # check against authors' code
        for k in ident:
            if abs(ident[k][0] - pms[0][k]) > 1e-3:   # tie order differs from np.argsort when confidences saturate
                u = (1 - logits_list[0].softmax(1).max(1).values) if unc is None else unc
                print(f'  note: {name}, {method}: {k} {ident[k][0]:.4f} here vs {pms[0][k]:.4f} authors; '
                      f'{len(u) - len(torch.unique(u))} tied uncertainties', flush=True)
        bms = [boot_metrics(l, yt, IDX, unc) for l in logits_list]
        BOOT[(name, method)] = {k: np.mean([b[k] for b in bms], 0) for k in bms[0]}

    zstat = wL0 * zLt + wS0 * zSt
    released = 1 - zstat.softmax(1).gather(1, zLt.argmax(1, keepdim=True)).squeeze(1)
    record('static (Part A, released conf)', [zstat], released)
    record(REF, [zstat])
    record('3dy recipe on raw logits (authors, unregularised)', [fit_3dy(zLv, zSv, yv)(zLt, zSt)])
    for method, kind, inp, hidden in VARIANTS:
        fv, ft = feats[inp]
        lam, sc = cv_lambda(kind, hidden, fv, zLv, zSv, yv, wL0, wS0)
        preds = [fit(kind, hidden, lam, fv, zLv, zSv, yv, wL0, wS0, seed=s)(ft, zLt, zSt) for s in (SEEDS if hidden else [0])]
        record(method, preds)
        chosen.append(dict(duo=name, method=method, lam=lam, **{f'cv_nll@{l:g}': v for l, v in sc.items()}))
    print(f'{name}: done ({time.time() - t0:.0f}s)', flush=True)

# ---------------------------------------------------------------- tables
res = pd.DataFrame(rows)
res.to_csv(OUT / 'per_duo.csv', index=False)
lam_df = pd.DataFrame(chosen); lam_df.to_csv(OUT / 'lambda_cv.csv', index=False)
order = list(dict.fromkeys(res.method))
names = list(dict.fromkeys(res.duo))

ci_rows, summary = [], []
for m in order:
    r = res[res.method == m].set_index('duo').loc[names]
    ref = res[res.method == REF].set_index('duo').loc[names]
    s = dict(method=m, **r[['acc', 'nll', 'ece', 'aurc', 'auroc', 'sac98']].mean().to_dict())
    for met in ['nll', 'ece', 'aurc']:
        delta = np.stack([BOOT[(n, m)][met] - BOOT[(n, REF)][met] for n in names])      # duos x B
        point = (r[met] - ref[met]).values
        lo, hi = np.percentile(delta, [2.5, 97.5], axis=1)
        sig_better, sig_worse = int(((hi < 0)).sum()), int(((lo > 0)).sum())
        mlo, mhi = np.percentile(delta.mean(0), [2.5, 97.5])
        s.update({f'Δ{met}': point.mean(), f'Δ{met} 95% CI': f'[{mlo:+.4f}, {mhi:+.4f}]',
                  f'{met} better/worse (sig)': f'{int((point < 0).sum())}/{int((point > 0).sum())} ({sig_better}/{sig_worse})'})
        for n, p_, l_, h_ in zip(names, point, lo, hi):
            ci_rows.append(dict(method=m, duo=n, metric=met, delta=p_, ci_low=l_, ci_high=h_))
    summary.append(s)
summary = pd.DataFrame(summary).set_index('method')
summary.to_csv(OUT / 'summary.csv')
pd.DataFrame(ci_rows).to_csv(OUT / 'per_duo_bootstrap_ci.csv', index=False)

pd.set_option('display.width', 300); pd.set_option('display.max_columns', 50)
print(f'\nMean over {len(names)} Duos, {DATASET} test. Δ = method − static (max-prob conf); CI: paired bootstrap of the mean Δ.')
print('better/worse = Duos with a lower/higher value; (sig) = per-Duo 95% CI excludes 0.')
print(summary[['acc', 'nll', 'ece', 'aurc', 'auroc', 'sac98']].round(3).to_string())
for met in ['nll', 'ece', 'aurc']:
    print(f'\n{met}:'); print(summary[[f'Δ{met}', f'Δ{met} 95% CI', f'{met} better/worse (sig)']].to_string())
print('\nChosen lambda (count of Duos):')
print(lam_df.groupby('method').lam.value_counts().unstack(fill_value=0).to_string())
print('\nPer-Duo AURC:'); print(res.pivot(index='duo', columns='method', values='aurc')[order].loc[names].round(3).to_string())
