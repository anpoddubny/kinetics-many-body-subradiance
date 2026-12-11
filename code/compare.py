# SPDX-License-Identifier: MIT
"""Plot the saved results of the programs for one chain (read from the .npz files only).

If you use this code, please cite: A. N. Poddubny, Kinetics of many-body subradiance in atom chains with strong hopping
(preprint, 2026); MIT licence, see LICENSE in this folder.  For the nearest-neighbour correlated loss please also cite
A. Pocklington and A. A. Clerk, PRX Quantum 6, 030349 (2025), and R. Daraban et al., arXiv:2605.16494 (2026).

Free-space emission (default): gge_open.py and config_sampling.py for the same N and d.  Nearest-neighbour correlated loss
(--loss nn): gge_open.py --loss nn (strong hopping) and the exact trajectories of benchmark_nn.py at hopping J (and J_2f).
Panel (a): number of excitations per atom n_exc/N against tau = Gamma_0 t.  Panel (b): running exponent -d ln n_exc/d ln tau = tau R/n_exc, with R = -dn_exc/dtau
the photon emission (loss) rate computed by each method (GGE: R = sum_{n,m} Gamma_nm <sigma_n^+ sigma_m^->_GGE; sampling: mean over trajectories
of the total decay rate K_A of the occupied configuration A, each trajectory averaged over its jump times); for benchmark_nn.py, which stores n_exc only, the exponent is
-d ln n_exc/d ln tau from differences between neighbouring output times, drawn where at least 100 excitations remain summed over the
trajectories.  Shaded: one standard error of the sampled n_exc.

  python compare.py [--N 24] [--d 0.025] [--dir results] [--tag TAG]   -> <dir>/compare_N<N>_d<d>[_<tag>].png, .pdf
  python compare.py --loss nn [--N 24] [--J 100] [--J2f 0] ...  -> <dir>/compare_N<N>_J<J>[_J2f<J2f>]_nn[_<tag>].png, .pdf
(--dir is read and written: use a folder you trust)
"""
import argparse
from pathlib import Path
import numpy as np
import chain
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLE = {'font.family': 'serif', 'font.serif': ['CMU Serif', 'Computer Modern Roman', 'DejaVu Serif'], 'mathtext.fontset': 'cm',
         'axes.linewidth': 1.0, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
         'xtick.major.size': 7, 'ytick.major.size': 7, 'xtick.minor.size': 3.5, 'ytick.minor.size': 3.5,
         'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
         'axes.labelsize': 15, 'legend.fontsize': 11, 'legend.frameon': False, 'axes.grid': False}
C_GGE = (0.267, 0.005, 0.329)


def sampled(ax, t, n, se, N, m, label):
    ax.fill_between(t[m], ((n-se)/N)[m], ((n+se)/N)[m], color='0.75', lw=0)
    ax.plot(t[m], (n/N)[m], color='k', lw=1.2, ls='--', dashes=(3, 2), label=label)


def main():
    ap = argparse.ArgumentParser(description='Plot the results of gge_open.py with config_sampling.py, or with benchmark_nn.py (--loss nn).')
    ap.add_argument('--N', type=int, default=24); ap.add_argument('--d', type=float, default=0.025); ap.add_argument('--dir', default='results')
    ap.add_argument('--loss', choices=('free', 'nn'), default='free', help='free: free-space emission at spacing d (default); nn: nearest-neighbour correlated loss')
    ap.add_argument('--J', type=float, default=100., help='--loss nn: hopping of the benchmark_nn.py run in units of Gamma_0 (default 100)')
    ap.add_argument('--J2f', type=float, default=0., help='--loss nn: J2f of the benchmark_nn.py run (default 0)')
    ap.add_argument('--tag', default='', help='suffix of the result files, as given to the programs')
    a = ap.parse_args(); D = Path(a.dir); nn = a.loss == 'nn'
    if nn:
        from benchmark_nn import traj_stem
        files = {'gge': Path(f'{chain.result_stem(D, "gge", a.N, a.d, a.tag, "nn")}.npz'), 'traj': Path(f'{traj_stem(D, a.N, a.J, a.tag, a.J2f)}.npz')}
        what, progs = f'N = {a.N}, nearest-neighbour loss', 'gge_open.py --loss nn and/or benchmark_nn.py'
    else:
        files = {k: Path(f'{chain.result_stem(D, k, a.N, a.d, a.tag)}.npz') for k in ('gge', 'config')}
        what, progs = f'N = {a.N}, d = {a.d:g}', 'gge_open.py and/or config_sampling.py'
    out = (Path(str(traj_stem(D, a.N, a.J, a.tag, a.J2f)).replace(f'{D/"traj"}_', f'{D/"compare"}_', 1)) if nn
           else chain.result_stem(D, 'compare', a.N, a.d, a.tag, a.loss)); have = {k: f.exists() for k, f in files.items()}
    if not any(have.values()):
        raise SystemExit(f'no results for {what} in {D}: run {progs} first')
    for k in files:
        if have[k]:
            with np.load(files[k]) as z:
                loss = str(z['loss']) if 'loss' in z.files else 'free'
                if z['N'].item() != a.N or loss != a.loss or (not nn and float(z['d']) != a.d):
                    raise SystemExit(f'{files[k]} does not hold the requested {what}')
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8)); lo, hi = [], []
    if have.get('config'):
        c = np.load(files['config']); t = c['tau']; m = t > 0; N = int(c['N'])
        sampled(ax[0], t, c['n_exc'], c['n_exc_se'], N, m, f'configuration sampling, {int(c["ntraj_done"])} trajectories' + ('' if bool(c['complete']) else ' (incomplete run)'))
        m2 = m & np.isfinite(c['running_exponent']) & (c['n_exc'] > 0)
        ax[1].fill_between(t[m2], (c['running_exponent']-c['running_exponent_se'])[m2], (c['running_exponent']+c['running_exponent_se'])[m2], color='0.75', lw=0)
        ax[1].plot(t[m2], c['running_exponent'][m2], color='k', lw=1.2, ls='--', dashes=(3, 2))
        lo.append(t[m][0]); hi.append(t[-1])
    if have.get('traj'):
        r = np.load(files['traj']); t = r['tau']; N = int(r['N']); n = r['n_exc']; M = int(r['ntraj']); m = (t > 0) & (n > 0)
        sampled(ax[0], t, n, r['n_exc_se'], N, m, rf'{M} trajectories, $J={float(r["J"]):g}\Gamma_0$' + (rf', $J_2^{{\rm f}}={float(r["J2f"]):g}J$' if 'J2f' in r.files and float(r['J2f']) else ''))
        with np.errstate(divide='ignore', invalid='ignore'):
            ex = -np.diff(np.log(n))/np.diff(np.log(t)); tm = np.sqrt(t[1:]*t[:-1])
        m2 = (t[:-1] > 0) & (n[1:]*M >= 100) & np.isfinite(ex)
        ax[1].plot(tm[m2], ex[m2], color='k', lw=1.2, ls='--', dashes=(3, 2))
        lo.append(t[m][0]); hi.append(t[m][-1])
    if have['gge']:
        g = np.load(files['gge']); t = g['tau']; N = int(g['N']); m = (t > 0) & (g['n_exc'] > float(g['n_exc_floor']))   # n_exc below the integration accuracy: not drawn
        ax[0].plot(t[m], (g['n_exc']/N)[m], color=C_GGE, lw=1.4, label='GGE kinetic equation')
        ax[1].plot(t[m], (t*g['R']/g['n_exc'])[m], color=C_GGE, lw=1.4)
        lo.append(t[m][0]); hi.append(t[m][-1])
    if not max(lo) < min(hi):
        raise SystemExit(f'no time interval to plot: the results cover tau >= {max(lo):g} and tau <= {min(hi):g} (both > 0); '
                         'run with a larger --tmax (the time grid has a step of 0.01 below tau = 3)')
    for b in ax:
        b.set_xscale('log'); b.set_xlim(max(lo), min(hi)); b.set_xlabel(r'$\tau=\Gamma_0 t$')
    ax[0].set_yscale('log'); ax[0].set_ylabel(r'$n_{\rm exc}/N$'); ax[1].set_ylabel(r'$-{\rm d}\ln n_{\rm exc}/{\rm d}\ln\tau$'); ax[1].set_ylim(0, None)
    ax[0].legend(loc='lower left')
    for b, lab in zip(ax, ('(a)', '(b)')):
        b.set_title(lab, loc='left', fontsize=13)
    model = 'nearest-neighbour correlated loss' if nn else rf'$d={a.d:g}\lambda_0$, dipoles along the chain'
    fig.suptitle(rf'open chain, $N={a.N}$, {model}, all atoms excited at $\tau=0$', fontsize=12, y=0.985)
    fig.tight_layout(pad=0.3); fig.subplots_adjust(top=0.86)
    for ext in ('png', 'pdf'):
        chain.save_atomic(f'{out}.{ext}', lambda p: fig.savefig(p, format=ext, dpi=150, bbox_inches='tight', pad_inches=0.02))
    print(f'wrote {out}.png, .pdf' + ('' if all(have.values()) else f' (only {[k for k in have if have[k]][0]} results found)'))


if __name__ == '__main__':
    main()
