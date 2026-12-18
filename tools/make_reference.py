#!/usr/bin/env python3
"""Developer tool (the trainer itself needs no Python): regenerate tests/fixtures from param_train.py.

  pnam-toy-dataset /tmp/toy
  python tools/make_reference.py --pn <parametric-nam checkout> --toy /tmp/toy --out tests/fixtures
"""
import argparse, contextlib, copy, csv, io, json, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--pn', required=True)
ap.add_argument('--toy', required=True, type=Path)
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
sys.path.insert(0, a.pn)
import param_train as pt

torch.set_num_threads(4)
out = a.out
out.mkdir(parents=True, exist_ok=True)
meta = {'torch': torch.__version__, 'numpy': np.__version__}


def f32(name, x):
    np.asarray(x, np.float32).tofile(out / f'{name}.f32')


def build(P, seed):
    torch.manual_seed(seed)
    return pt.SlimmableParametricA2(P, widths=[4, 8])


def flat_grads(m):
    g = lambda p: (p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
    v = [g(m.rechannel.weight)]
    for l in m.layers:
        v += [g(l.conv.weight), g(l.conv.bias), g(l.mixin.weight), g(l.l1x1.weight), g(l.l1x1.bias),
              g(l.film.net.weight), g(l.film.net.bias)]
    v += [g(m.head.weight), g(m.head.bias), g(m.head_scale).reshape(1)]
    return torch.cat(v).numpy()


# --- initial weights
meta['init'] = []
for P, seed in ((1, 7), (2, 42), (5, 3)):
    model = build(P, seed)
    for w, m in zip((4, 8), model.submodels):
        f32(f'init_p{P}_w{w}', m.export_weights())
    meta['init'].append({'P': P, 'seed': seed})

# --- forward, loss and gradients (float64 PyTorch from identical float32 weights)
B, T, P = 3, 2560, 2
rng = np.random.default_rng(11)
x = (rng.standard_normal((B, T)) * 0.25).astype(np.float32)
y = (np.tanh(2 * x) * 0.4 + 0.02 * rng.standard_normal((B, T))).astype(np.float32)
k = rng.random((B, P)).astype(np.float32)
yq = y.copy()
yq[:2] *= 1e-3          # near-silent targets: the ESR floor is active
for n, v in (('batch_audio', x), ('batch_target', y), ('batch_target_quiet', yq), ('batch_knobs', k)):
    f32(n, v)
torch.set_default_dtype(torch.float64)
pt._HANN_CACHE.clear()
variants = {'default': ({}, False), 'quiet': ({}, True), 'mse': ({'kind': 'mse'}, False),
            'noemph': ({'pre_emph': 0.0}, False), 'nomrstft': ({'mrstft_weight': 0.0}, False)}
meta['batch'] = {'B': B, 'T': T, 'P': P, 'seed': 42, 'variants': {}}
for name, (kw, quiet) in variants.items():
    torch.set_default_dtype(torch.float32)
    model = build(P, 42)
    torch.set_default_dtype(torch.float64)
    model = model.double()
    crit = pt.ParamLoss(**kw)
    xx = torch.from_numpy(x).double()[:, None]
    yy = torch.from_numpy(yq if quiet else y).double()[:, None]
    kk = torch.from_numpy(k).double()
    cache = crit.precompute(yy)
    total = 0.0
    per, esr = [], []
    for w, m in zip((4, 8), model.submodels):
        pred = m(xx, kk)
        loss = crit(pred, yy, cache)
        loss.backward()
        per.append(loss.item())
        esr.append(pt.esr_per_example(pred.detach(), yy, 0.05).item())
        f32(f'grad_{name}_w{w}', flat_grads(m))
        if name == 'default':
            f32(f'output_w{w}', pred.detach()[:, 0].numpy())
    meta['batch']['variants'][name] = {'loss': per, 'esr': esr, 'quiet': quiet}
torch.set_default_dtype(torch.float32)
pt._HANN_CACHE.clear()

# --- random streams
np.random.seed(123)
meta['np_randint'] = {str(n): [int(np.random.randint(0, n)) for _ in range(20)] for n in (7, 1000, 8000000)}
meta['default_rng'] = []
for entropy, n in (([42, 0, 0], 8), ([42, 17, 3], 5000), ([7, 100000, 1], 3000000000), ([4294967295, 5, 0], 12345)):
    g = np.random.default_rng(entropy)
    meta['default_rng'].append({'entropy': entropy, 'n': n, 'values': [int(g.integers(0, n)) for _ in range(12)]})
meta['split'] = []
for nc, rep, vs, seed in ((6, 20, 0.05, 42), (35, 20, 0.05, 1), (9, 7, 0.3, 5), (4, 1, 0.1, 3)):
    tr, va = pt.grouped_random_split(nc * rep, nc, vs, seed)
    meta['split'].append({'combos': nc, 'repeats': rep, 'val_split': vs, 'seed': seed, 'train': tr, 'val': va})

# --- clipping + AdamW with the two parameter groups, on made-up gradients
model = build(2, 42)
is_cond = lambda n: '.film.' in n
opt = torch.optim.AdamW([{'params': [p for n, p in model.named_parameters() if not is_cond(n)], 'lr': 3e-4},
                         {'params': [p for n, p in model.named_parameters() if is_cond(n)], 'lr': 1.5e-3}],
                        weight_decay=1e-5)
norms = []
for step in range(20):
    for t, m in enumerate(model.submodels):
        ps = [m.rechannel.weight]
        for l in m.layers:
            ps += [l.conv.weight, l.conv.bias, l.mixin.weight, l.l1x1.weight, l.l1x1.bias, l.film.net.weight,
                   l.film.net.bias]
        ps += [m.head.weight, m.head.bias, m.head_scale]
        total = sum(p.numel() for p in ps)
        g = (np.sin(np.arange(total) * 0.37 + step + t) * (0.5 if step % 3 else 1e-4)).astype(np.float32)
        o = 0
        for p in ps:
            last = p is m.layers[-1].l1x1.weight or p is m.layers[-1].l1x1.bias
            p.grad = None if last else torch.from_numpy(g[o:o + p.numel()].copy()).reshape(p.shape)
            o += p.numel()
    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
    opt.step()
for w, m in zip((4, 8), model.submodels):
    f32(f'adamw_w{w}', m.export_weights())
meta['adamw'] = {'steps': 20, 'norms': norms}


# --- learning-rate schedules, driven the way main() drives them
def sched_open(epochs, period, mult, cap, decay, floor, lr):
    ps = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    o = torch.optim.AdamW([{'params': [ps[0]], 'lr': lr}, {'params': [ps[1]], 'lr': 5 * lr}])
    s = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(o, T_0=period, T_mult=mult, last_epoch=-1)
    rows = []
    for _ in range(epochs):
        s.step()
        early = pt.early_restart_at_floor(s, o, floor)
        rows.append([s.get_last_lr()[0], o.param_groups[1]['lr'], s.T_cur, s.T_i, o.param_groups[0]['initial_lr']])
        ended = s.T_cur == 0
        if ended and decay != 1.0:
            n = early[0] if early is not None else s.T_i / max(1, mult)
            f = pt.restart_decay_factor(n, period, decay)
            for g in o.param_groups:
                g['initial_lr'] *= f
            s.base_lrs = [g['initial_lr'] for g in o.param_groups]
        if ended:
            pt.cap_sgdr_cycle(s, cap)
    return {'epochs': epochs, 'period': period, 'mult': mult, 'cap': cap, 'decay': decay, 'floor': floor, 'lr': lr,
            'rows': rows}


meta['schedule_open'] = [sched_open(120, 7, 2, 40, 0.9, 0.0, 3e-4), sched_open(200, 20, 2, 60, 0.97, 1e-5, 3e-4),
                         sched_open(60, 10, 1, 0, 0.5, 2e-5, 3e-4)]
p = torch.nn.Parameter(torch.zeros(1))
o = torch.optim.AdamW([{'params': [p], 'lr': 3e-4}])
s = torch.optim.lr_scheduler.CosineAnnealingLR(o, 30)
rows = []
for _ in range(30):
    o.step()
    s.step()
    rows.append(s.get_last_lr()[0])
meta['schedule_fixed'] = {'epochs': 30, 'lr': 3e-4, 'rows': rows}

# --- export_nam of the seed-42 model on the toy dataset
ds = pt.ParamDataset(str(a.toy), crop_len=4096)
model = build(2, 42)
nam = model.export_nam(ds.config, {'version': '0.7.0'}, sample_rate=48000, input_audio=ds.inp)
for sm in nam['config']['submodels']:
    sm['model'].pop('weights')
meta['export'] = nam

# --- whole runs of param_train.main() on the toy dataset
log = []
orig_item = pt.ParamDataset.item_at


def item_at(self, real_idx, start):
    if start is None and self.sig_len_for(real_idx) > self.crop_len:
        real_draw = self._draw_train_start
        def draw():
            v = real_draw()
            log.append([int(real_idx), int(v)])
            return v
        self._draw_train_start = draw
        try:
            return orig_item(self, real_idx, start)
        finally:
            del self._draw_train_start
    log.append([int(real_idx), int(start or 0)])
    return orig_item(self, real_idx, start)


pt.ParamDataset.item_at = item_at
base = ['--batch-size', '4', '--crop-len', '4096', '--steps-per-epoch', '5', '--device', 'cpu', '--seed', '5',
        '--skip-param-sensitivity', '--skip-per-combo-esr']
runs = {'fixed': ['--epochs', '6'],
        'open': ['--epochs', '0', '--restart-period', '2', '--restart-max-period', '4', '--stale-epochs', '0',
                 '--stale-cycles', '2', '--restart-lr-floor', '0'],
        'randomval': ['--epochs', '3', '--holdout-frac', '0', '--loss', 'mse', '--val-passes', '2']}
meta['runs'] = {}
for name, extra in runs.items():
    log.clear()
    with tempfile.TemporaryDirectory() as d:
        argv = ['param_train.py', '--dataset', str(a.toy), '--output', f'{d}/m.param.nam', '--checkpoint-dir',
                f'{d}/ck'] + base + extra
        stop = pt.should_stop
        count = [0]
        def should_stop(_):
            count[0] += 1
            return count[0] >= 8
        pt.should_stop = should_stop
        sys.argv = argv
        with contextlib.redirect_stderr(io.StringIO()):
            pt.main()
        pt.should_stop = stop
        rows = list(csv.reader(open(f'{d}/ck/metrics.csv')))
    meta['runs'][name] = {'args': base + extra, 'metrics': rows, 'crops': [list(c) for c in log]}

# --- optional features: widths, knob encoder, spectral norm
def tier_params(m):
    """one tier's parameters in export order (spectral norm: the unnormalised weights)"""
    def w(mod):
        return mod.parametrizations.weight.original if hasattr(mod, 'parametrizations') else mod.weight
    v = []
    if m.cond_enc is not None:
        for lin in m.cond_enc.linears:
            v += [lin.weight, lin.bias]
    v.append(m.rechannel.weight)
    for l in m.layers:
        v += [w(l.conv), l.conv.bias, w(l.mixin), w(l.l1x1), l.l1x1.bias, l.film.net.weight, l.film.net.bias]
    return v + [m.head.weight, m.head.bias, m.head_scale]


def flat(m, grad=False):
    return torch.cat([((p.grad if p.grad is not None else torch.zeros_like(p)) if grad else p).detach().flatten()
                      for p in tier_params(m)]).numpy()


xs = torch.from_numpy(x[:2]).double()[:, None]
ys = torch.from_numpy(y[:2]).double()[:, None]
ks = torch.from_numpy(k[:2]).double()
meta['features'] = {}
cases = {'cond': dict(widths=[4, 8], cond_hidden=6), 'widths': dict(widths=[3, 5, 8]),
         'wide': dict(widths=[1, 12, 20]), 'spectral': dict(widths=[4, 8], spectral_norm=True),
         'spectralcond': dict(widths=[2, 8], spectral_norm=True, cond_hidden=3)}
for name, kw in cases.items():
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(42)
    model = pt.SlimmableParametricA2(P, **kw)
    for w, m in zip(kw['widths'], model.submodels):
        f32(f'feat_{name}_init_w{w}', flat(m))
    next_draw = torch.randint(0, 1000000, (4,)).tolist()
    pt._HANN_CACHE.clear()
    torch.set_default_dtype(torch.float64)
    model = model.double()
    model.train()
    crit = pt.ParamLoss()
    cache = crit.precompute(ys)
    per = []
    for w, m in zip(kw['widths'], model.submodels):
        pred = m(xs, ks)            # with spectral norm: one power iteration, then forward
        loss = crit(pred, ys, cache)
        loss.backward()
        per.append(loss.item())
        f32(f'feat_{name}_output_w{w}', pred.detach()[:, 0].numpy())
        f32(f'feat_{name}_grad_w{w}', flat(m, True))
    meta['features'][name] = {'widths': kw['widths'], 'H': kw.get('cond_hidden', 0),
                              'spectral': kw.get('spectral_norm', False), 'loss': per, 'next_draw': next_draw}
torch.set_default_dtype(torch.float32)
pt._HANN_CACHE.clear()

# export_nam with the knob encoder
ds = pt.ParamDataset(str(a.toy), crop_len=4096)
torch.manual_seed(42)
model = pt.SlimmableParametricA2(2, widths=[4, 8], cond_hidden=6)
nam = model.export_nam(ds.config, {'version': '0.7.0'}, sample_rate=48000, input_audio=ds.inp)
for sm in nam['config']['submodels']:
    sm['model'].pop('weights')
meta['export_cond'] = nam

# --- end-of-run reports, on initial weights
import soundfile as sf
import per_combo_esr as pce
model = build(2, 42)
sweep = sf.read(str(a.toy / 'sweep.wav'))[0][:48000]
meta['reports'] = {'sensitivity': [], 'esr': [], 'summary': [], 'csv': []}
for w, m in zip((4, 8), model.submodels):
    s = pt.param_sensitivity(m, 'cpu', sweep)
    meta['reports']['sensitivity'].append([s['param_0'], s['param_1']])
    res = pce.compute_per_combo_esr(m, ds.inp, ds.outputs, ds.samples, ds.param_names, 'cpu')
    meta['reports']['knobs'] = [[r[n] for n in ds.param_names] for r in res]
    meta['reports']['esr'].append([r['esr'] for r in res])
    meta['reports']['summary'].append(pce.summarize(res, f'w{w}'))
    with tempfile.TemporaryDirectory() as d:
        pce.write_csv(res, ds.param_names, Path(d) / 'x.csv')
        meta['reports']['csv'].append((Path(d) / 'x.csv').read_bytes().decode())
meta['reports']['names'] = list(ds.param_names)
meta['reports']['repr'] = [[v, repr(v)] for v in
                           (0.0, 1.0, 0.1, 100.0, 1e-5, 1.5e-7, 1234567.0, 1e16, 1.2345e22, 0.0001, 2 / 3)]

# --- whole runs with the optional features
base_f = ['--batch-size', '4', '--crop-len', '4096', '--steps-per-epoch', '5', '--device', 'cpu', '--seed', '5',
          '--skip-param-sensitivity', '--skip-per-combo-esr']
feature_runs = {
    'cond': ['--epochs', '4', '--cond-hidden', '6'],
    'spectral': ['--epochs', '4', '--spectral-norm'],
    'widths': ['--epochs', '3', '--widths', '3,5,8'],
    'single': ['--epochs', '3', '--widths', '6'],
    'boostclip': ['--epochs', '4', '--knob-boost', 'Gain=3', '--per-tier-clip', '--clip-norm', '0.5'],
    'boost': ['--epochs', '4', '--knob-boost', 'Tone=4,Gain=0.5', '--cond-hidden', '3'],
    'freeze': ['--epochs', '4', '--freeze-tiers', 'lite'],
    # factors below 1 make any epoch without a large improvement count as diverged, so the guard
    # acts at an ordinary learning rate where the two trainers' numbers stay comparable
    'rollback': ['--epochs', '14', '--rollback-factor', '0.8', '--rollback-every', '1', '--rollback-patience', '2',
                 '--rollback-lr-recover', '1', '--max-rollbacks', '3'],
    'rollbackrecover': ['--epochs', '9', '--lr', '3e-3', '--rollback-factor', '0.7', '--rollback-every', '1',
                        '--rollback-lr-recover', '1', '--max-rollbacks', '3'],
    'rollbackopen': ['--epochs', '0', '--restart-period', '3', '--restart-max-period', '6', '--stale-epochs', '0',
                     '--stale-cycles', '9', '--rollback-factor', '0.8', '--rollback-every', '1'],
    'nonfinite': ['--epochs', '3', '--lr', '1e30', '--skip-nonfinite-grad'],
    'initfrom': ['--epochs', '3'],
    'initspectral': ['--epochs', '3', '--spectral-norm', '--freeze-tiers', 'lite'],
}
meta['feature_runs'] = {}
for name, extra in feature_runs.items():
    with tempfile.TemporaryDirectory() as d:
        def run(tag, more):
            sys.argv = ['param_train.py', '--dataset', str(a.toy), '--output', f'{d}/{tag}.param.nam',
                        '--checkpoint-dir', f'{d}/{tag}'] + base_f + more
            stop = pt.should_stop
            count = [0]
            def should_stop(_):
                count[0] += 1
                return count[0] >= 10
            pt.should_stop = should_stop
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                pt.main()
            pt.should_stop = stop
            return list(csv.reader(open(f'{d}/{tag}/metrics.csv'))), err.getvalue()
        source = None
        if name.startswith('init'):
            source = ['--epochs', '2']
            run('source', source)
            more = extra + ['--init-from', f'{d}/source/latest.pt']
        else:
            more = extra
        rows, err = run('main', more)
    meta['feature_runs'][name] = {'args': base_f + extra, 'source': base_f + source if source else [], 'metrics': rows,
                                  'guard': [l.strip() for l in err.splitlines()
                                            if l.strip().startswith(('[rollback', '[guard]'))]}
    print(name, rows[-1][:8], meta['feature_runs'][name]['guard'][:6])

(out / 'reference.json').write_text(json.dumps(meta, separators=(',', ':')))
print('wrote', out)
