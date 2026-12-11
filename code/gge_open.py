# SPDX-License-Identifier: MIT
"""Kinetic equation for the mode occupations in a generalized Gibbs ensemble (GGE), open chain.

If you use this code, please cite: A. N. Poddubny, Kinetics of many-body subradiance in atom chains with strong hopping
(preprint, 2026); MIT licence, see LICENSE in this folder.  With --loss nn please also cite the papers on the
nearest-neighbour correlated loss model: A. Pocklington and A. A. Clerk, PRX Quantum 6, 030349 (2025), and R. Daraban et al., arXiv:2605.16494 (2026).
The equation has the form of the time-dependent GGE equation for Jordan-Wigner fermions with local losses of F. Riggio et al.,
Phys. Rev. A 109, 023311 (2024), here with a non-local decay matrix Gamma_nm.

Model: N two-level atoms in an open chain with spacing d, dipoles along the chain (decay matrix Gamma_nm of chain.py), or
with --loss nn the nearest-neighbour correlated loss of chain.py, strong nearest-neighbour hopping, all atoms excited at
tau = Gamma_0 t = 0.  At strong hopping the state is approximated
by the GGE of the Jordan-Wigner fermions in the hopping modes k = pi nu/(N+1),
    rho_GGE ~ exp(-sum_k lambda_k n_k),
and the occupations f_k = <n_k> obey
    df_k/dtau = sum_{n,m} (Gamma_nm/Gamma_0) Re <sigma_n^+ [n_k, sigma_m^-]>_GGE,
with f_k = 1 for all k at tau = 0.  Number of excitations n_exc = sum_k f_k; photon emission rate (per Gamma_0)
    R = sum_{n,m} (Gamma_nm/Gamma_0) <sigma_n^+ sigma_m^->_GGE = -dn_exc/dtau.

Evaluation of the right-hand side.  sigma_n^+ sigma_m^- = c_n^dag prod_{n<l<m} (1 - 2 c_l^dag c_l) c_m is a Gaussian average,
a determinant over the sites between n and m (covariance C_ab = <c_a^dag c_b> = sum_k psi_k(a) f_k psi_k(b)).  With
B = [l..r] the sites between the pair, A = C_BB - 1/2, G_B = A^{-1}, the averages and their derivatives with respect to C
are written through G_B, det A and the column h = C[B, r+1]; the inverses of all intervals are obtained by growing each
interval by one site to the right,
    sigma = C_ee - 1/2 - h^T G_B h,   G_{B+e} = [[G_B + t t^T/sigma, -t/sigma], [-t^T/sigma, 1/sigma]],   t = G_B h,
which costs O(N^4) per right-hand side.  Every grown inverse is tested with a probe vector and recomputed by a direct
inverse if the test fails; intervals with max|G_B| > GMAX (A nearly singular) are evaluated without inverses, from the
adjugate of the bordered matrix obtained by a singular value decomposition.  The --check option compares the right-hand
side with a direct evaluation of Re <sigma_n^+ [n_k, sigma_m^-]> in the 2^N-dimensional space at N = 6.

Integration: scipy DOP853, rtol 1e-10, atol 1e-13; output at tau = 0, 0.01, ..., 2.99 and 200 logarithmic points from 3 to tmax.
Below n_exc = 1e6 atol N the error of the running exponent tau R/n_exc can exceed about 0.1, and further down n_exc itself is
integration noise (it can be slightly negative): from there tau R/n_exc is given as nan, and compare.py does not plot either quantity.

  python gge_open.py [--N 24] [--d 0.025] [--tmax 100] [--out results] [--tag TAG]
      -> <out>/gge_N<N>_d<d>[_<tag>].npz (tau, n_exc, R, f[tau, k]) and .txt (tau, n_exc, R, tau R/n_exc)
  python gge_open.py --loss nn [--N 24] [--tmax 100] ...   -> <out>/gge_N<N>_nn[_<tag>].npz, .txt
  python gge_open.py --check
"""
import os
for _k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse
import time
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy.integrate import solve_ivp
import chain

GMAX = 1e6        # max|G_B| above which an interval is evaluated by the adjugate route
RTOL, ATOL = 1e-10, 1e-13   # tolerances of the integration; below n_exc = 1e6 ATOL N the error of tau R/n_exc can exceed about 0.1
RES_TOL = 1e-9    # probe residual max|A (G z) - z| > 1.5 RES_TOL max|z| -> the grown inverse is recomputed directly
_PROBE = {}


def _probe(N):
    if N not in _PROBE:
        _PROBE[N] = np.random.default_rng(12345).uniform(.5, 1.5, N)*np.random.default_rng(54321).choice([-1., 1.], N)
    return _PROBE[N]


def _diagwin(a, off, shape):
    """View w[l, ...] = a[off + l*(1, 1, ..), ...] sliding along the main diagonal of a (2 or 3 axes); writes do not overlap for distinct l."""
    s = a.strides
    if a.ndim == 2 and len(shape) == 2:      # w[l, k] = a[o0 + l, o1 + l + k]
        return as_strided(a[off[0]:, off[1]:], shape=shape, strides=(s[0]+s[1], s[1]))
    if a.ndim == 2:                          # w[l, x, y] = a[o0 + l + x, o1 + l + y]
        return as_strided(a[off[0]:, off[1]:], shape=shape, strides=(s[0]+s[1], s[0], s[1]))
    return as_strided(a[off[0]:, off[1]:, off[2]:], shape=shape, strides=(s[0]+s[1]+s[2], s[1], s[2]))   # w[l, x, y] = a[o0 + l, o1 + l + x, o2 + l + y]


def adjugate(M):
    """Batched adjugate and determinant of M (..., m, m) from the singular value decomposition (no division)."""
    m = M.shape[-1]
    if m == 1:
        return np.ones_like(M), M[..., 0, 0]
    W, s, Vh = np.linalg.svd(M)
    pre = np.ones_like(s); suf = np.ones_like(s)
    for k in range(1, m):
        pre[..., k] = pre[..., k-1]*s[..., k-1]
        suf[..., m-1-k] = suf[..., m-k]*s[..., m-k]
    ph = np.linalg.det(W)*np.linalg.det(Vh)
    adj = ph[..., None, None]*np.einsum('...ks,...k,...rk->...sr', Vh.conj(), pre*suf, W.conj())
    return adj, ph*np.prod(s, axis=-1)


def _svd_route(C, Gam, l, m, a, K, Z):
    """Contributions of the pairs (l, e) and (e, l), e = l + m, from the adjugates of the bordered (m+1) x (m+1) matrices (exact for singular A)."""
    e = l+m; B = np.arange(l, e); g = Gam[l, e]
    if g == 0:
        return
    rows = np.append(B, l); cols = np.append(B, e); M = C[np.ix_(rows, cols)].copy(); M[np.arange(m), np.arange(m)] -= .5; M[m, 0] -= 1.
    adj, det = adjugate(-2*M[None]); adj = adj[0]; det = -.5*det[0]
    a[e] += 2*g*det; np.add.at(K[e], (cols[:, None], rows[None, :]), 2*g*adj); np.add.at(Z[e], rows, -g*adj[m])
    rows = np.append(B, e); cols = np.append(B, l); M = C[np.ix_(rows, cols)].copy(); M[np.arange(m), np.arange(m)] -= .5
    adj, det = adjugate(-2*M[None]); adj = adj[0]; det = -.5*det[0]
    a[l] += -2*g*det; np.add.at(K[l], (cols[:, None], rows[None, :]), -2*g*adj); np.add.at(Z[l], rows, g*adj[m])


def _direct(A):
    """LU inverse and c = det(-2A)/2 of a batch; singular members come back as inf (then handled by the adjugate route)."""
    try:
        Gi = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        Gi = np.empty_like(A)
        for k in range(len(A)):
            try:
                Gi[k] = np.linalg.inv(A[k])
            except np.linalg.LinAlgError:
                Gi[k] = np.inf
    return Gi, .5*np.linalg.det(-2*A)


def interval_sums(C, Gam, stats=None):
    """Sums over all site intervals: vectors a (N), tensors K (N, N, N), Z (N, N) for the real symmetric covariance C and decay matrix Gam."""
    N = len(C)
    Ah = C-.5*np.eye(N); z = _probe(N); dg = np.arange(N); gd = Gam[dg, dg]; cd = C[dg, dg]
    a = -2*gd*cd; K = np.zeros((N, N, N)); K[dg, dg, dg] = -2*gd; Z = np.zeros((N, N)); Z[dg, dg] = gd
    st = dict(lu=0, svd=0) if stats is None else stats
    Gb = None; cb = None; need_direct = np.zeros(N, bool)
    for m in range(1, N):
        n = N-m; A = _diagwin(Ah, (0, 0), (n, m, m)); h = _diagwin(C, (m, 0), (n, m))   # h[l, k] = C[l+m, l+k]
        if m == 1:
            with np.errstate(divide='ignore'):
                Gb = 1./A.copy()
            cb = -A[:, 0, 0]; redo = np.zeros(n, bool)
        else:
            zw = as_strided(z, shape=(n, m), strides=(z.strides[0], z.strides[0]))
            with np.errstate(invalid='ignore', over='ignore'):
                res = np.abs(np.matmul(A, np.matmul(Gb, zw[:, :, None]))[:, :, 0]-zw).max(1)
            redo = need_direct[:n] | ~(res <= RES_TOL*1.5)
            if redo.any():
                Gb[redo], cb[redo] = _direct(A[redo]); st['lu'] += int(redo.sum())
        with np.errstate(invalid='ignore'):
            gm = np.abs(Gb).reshape(n, -1).max(1)
        bad = ~(gm <= GMAX)
        if bad.any():
            for l in np.nonzero(bad)[0]:
                _svd_route(C, Gam, int(l), m, a, K, Z)
            Gb[bad] = 0.; cb[bad] = 0.; st['svd'] += int(bad.sum())
        t = np.matmul(Gb, h[:, :, None])[:, :, 0]; s = t[:, 0]; g0 = Gb[:, :, 0]; gl = Gam[dg[:n], dg[:n]+m]
        with np.errstate(invalid='ignore', over='ignore'):
            w = np.where(gl != 0, 2*gl*cb, 0.); ws = w*s
        a[m:] += ws; a[:n] += ws
        H = np.empty((n, m+1, m)); np.multiply(ws[:, None, None], Gb, out=H[:, :m, :]); H[:, :m, :] -= (w[:, None]*t)[:, :, None]*g0[:, None, :]; H[:, m, :] = w[:, None]*g0
        _diagwin(K, (m, 0, 0), (n, m+1, m))[...] += H
        _diagwin(K, (0, 0, 0), (n, m, m+1))[...] += H.transpose(0, 2, 1)
        _diagwin(Z, (m, 0), (n, m))[...] -= .5*w[:, None]*g0
        Zl = _diagwin(Z, (0, 0), (n, m+1)); Zl[:, :m] -= w[:, None]*t; Zl[:, m] += w
        if m < N-1:                                           # grow to [l..e], for l = 0..n-2
            k = n-1; need_direct[:k] = bad[:k]
            sig = Ah[dg[m:m+k], dg[m:m+k]]-np.einsum('nk,nk->n', h[:k], t[:k])
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                si = 1./sig; ts = t[:k]*si[:, None]
                Gn = np.empty((k, m+1, m+1)); np.multiply(ts[:, :, None], t[:k, None, :], out=Gn[:, :m, :m]); Gn[:, :m, :m] += Gb[:k]
                Gn[:, :m, m] = -ts; Gn[:, m, :m] = -ts; Gn[:, m, m] = si
                cb = -2*sig*cb[:k]
            Gb = Gn
    if not all(np.all(np.isfinite(x)) for x in (a, K, Z)):
        raise FloatingPointError('non-finite interval sums')
    return a, K, Z, st


def rhs(f, V, Gam, stats=None):
    """df_k/dtau for the occupations f (mode index nu - 1), V = chain.modes(N), Gam = decay matrix.  Photon rate R = -sum(df)."""
    N = len(f); C = (V*f)@V.T; C = .5*(C+C.T); a, K, Z, st = interval_sums(C, Gam, stats)
    U = (f-1)[:, None]*V.T                       # V^T (C - 1):  [mode, site]
    W = V*f                                      # C V:          [site, mode]
    df = np.einsum('ap,ab,bp->p', V, np.tril(Z@C, -1)-np.triu(Z@C), V)
    al = np.zeros((N, N)); be = W.copy()         # al = V[:j]^T (C-1)[:j, :],  be = C[:, j:] V[j:, :]
    Cm = C-np.eye(N)
    for j in range(1, N):
        al += np.outer(V[j-1], Cm[j-1]); be -= np.outer(C[:, j-1], V[j-1])
        df += 2*a[j]*np.einsum('ap,ap->p', V[:j], be[:j])
        KB = K[j]@be; KW = K[j]@W
        df -= np.einsum('px,xp->p', al, 2*KB-KW)+np.einsum('px,xp->p', U, KW-KB)
    return df


def time_grid(tmax):
    if tmax >= 3:
        return np.unique(np.concatenate([np.round(np.arange(0, 3, .01), 10), np.geomspace(3, tmax, 200)]))
    return np.unique(np.concatenate([np.round(np.arange(0, tmax, .01), 10), [tmax]]))


def run(N, d, tmax, out, tag='', overwrite=False, loss='free'):
    nn = loss == 'nn'; model = 'nearest-neighbour correlated loss' if nn else f'd = {d:g} lambda_0, dipoles along the chain'
    stem = chain.result_stem(out, 'gge', N, d, tag, loss)
    chain.check_overwrite(f'{stem}.npz', {'N': N, 'loss': loss, 'tmax': float(tmax)} if nn else {'N': N, 'd': float(d), 'tmax': float(tmax)}, overwrite)
    V = chain.modes(N); G = chain.decay(N, d, loss); tg = time_grid(tmax); st = dict(lu=0, svd=0); cnt = [0]; t0 = time.time()
    print(f'START GGE kinetic equation, open chain N = {N}, {model}, tau up to {tmax:g}, {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)

    def deriv(t, f):
        cnt[0] += 1
        if cnt[0] % 500 == 0:
            print(f'  tau = {t:8.3f}, n_exc = {f.sum():.4f}, right-hand sides {cnt[0]}, elapsed {time.time()-t0:.0f} s', flush=True)
        return rhs(f, V, G, st)

    sol = solve_ivp(deriv, (0., tg[-1]), np.ones(N), t_eval=tg, method='DOP853', rtol=RTOL, atol=ATOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    f = sol.y.T; n = f.sum(1); R = np.array([-rhs(x, V, G).sum() for x in f]); wall = time.time()-t0
    out.mkdir(parents=True, exist_ok=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        floor = 1e6*ATOL*N; table = np.column_stack((sol.t, n, R, np.where(n > floor, sol.t*R/n, np.nan)))
    Path(f'{stem}.npz').unlink(missing_ok=True)       # the old .npz goes first: an interrupted replacement leaves a .txt without .npz
    chain.save_atomic(f'{stem}.txt', lambda p: np.savetxt(p, table, fmt='%.10g',
                   header=f'GGE kinetic equation, open chain N = {N}, {model}, strong hopping, full inversion\n'
                          'tau = Gamma_0 t, n_exc = sum_k f_k, R = photon emission rate per Gamma_0 (= -dn_exc/dtau), tau R/n_exc '
                          f'(nan where n_exc <= {floor:g}, below the integration accuracy)\ntau n_exc R tauR/n_exc'))
    chain.save_atomic(f'{stem}.npz', lambda p: np.savez_compressed(p, tau=sol.t, n_exc=n, R=R, f=f, k=np.pi*np.arange(1, N+1)/(N+1), N=N, loss=loss, **({} if nn else {'d': d}), tmax=float(tmax), rtol=RTOL, atol=ATOL, n_exc_floor=floor,
                        rhs_calls=cnt[0], direct_inverses=st['lu'], adjugate_intervals=st['svd'], wall_s=wall, complete=True))   # after the .txt: marks a finished pair
    at1 = f'n_exc(1) = {np.interp(1, sol.t, n):.4f}, ' if tg[-1] >= 1 else ''
    if (n <= floor).any():
        print(f'note: n_exc falls below {floor:g} (integration accuracy) at tau = {sol.t[n <= floor][0]:.4g}; tau R/n_exc is nan from there', flush=True)
    print(f'DONE N = {N}, ' + ('nearest-neighbour loss' if nn else f'd = {d:g}') + f': {at1}n_exc({tg[-1]:.10g}) = {n[-1]:.4f}; '
          f'{cnt[0]} right-hand sides, {st["lu"]} direct inverses, {st["svd"]} adjugate intervals; {wall:.1f} s -> {stem}.npz, .txt', flush=True)


def check(N=6, seed=7):
    """Right-hand side and R against a direct evaluation in the 2^N-dimensional space (sites: |0> ground, |1> excited)."""
    rng = np.random.default_rng(seed); V = chain.modes(N); dim = 2**N
    sm = np.array([[0., 1.], [0., 0.]]); zz = np.diag([1., -1.]); one = np.eye(2)

    def site(op, n):
        out = np.ones((1, 1))
        for m in range(N):
            out = np.kron(out, op if m == n else one)
        return out
    smin = [site(sm, n) for n in range(N)]; Zs = [site(zz, n) for n in range(N)]
    cs = []
    for n in range(N):                                        # c_n = prod_{m<n} (1 - 2 n_m) sigma_n^-
        c = smin[n].copy()
        for m in range(n):
            c = Zs[m]@c
        cs.append(c)
    ck = [sum(V[n, k]*cs[n] for n in range(N)) for k in range(N)]; nk = [c.T@c for c in ck]
    worst = 0.
    for lab, G in (('d = 0.025', chain.decay_matrix(N, .025)), ('d = 0.2', chain.decay_matrix(N, .2)), ('nearest-neighbour loss', chain.decay_matrix_nn(N))):
        for f in (rng.uniform(.05, .95, N), np.ones(N), np.where(rng.random(N) < .5, 1., 0.), np.full(N, .5)):
            rho = np.eye(dim)
            for k in range(N):                                # GGE with occupations f_k: prod_k [f_k n_k + (1 - f_k)(1 - n_k)]
                rho = rho@(f[k]*nk[k]+(1-f[k])*(np.eye(dim)-nk[k]))
            rho /= np.trace(rho)
            df0 = np.array([sum(G[n, m]*np.trace(rho@smin[n].T@(nk[k]@smin[m]-smin[m]@nk[k])) for n in range(N) for m in range(N)) for k in range(N)])
            R0 = sum(G[n, m]*np.trace(rho@smin[n].T@smin[m]) for n in range(N) for m in range(N))
            df1 = rhs(f, V, G); e = max(np.abs(df1-df0).max(), abs(-df1.sum()-R0))/max(1., np.abs(df0).max()); worst = max(worst, e)
            print(f'N = {N}, {lab}, f = {np.array2string(f, precision=2)}: max |rhs - direct| (and |R - direct|) = {e:.1e}', flush=True)
    print(f'worst difference {worst:.1e}: ' + ('PASSED' if worst < 1e-10 else 'FAILED'), flush=True)
    if not worst < 1e-10:
        raise SystemExit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='GGE kinetic equation for the mode occupations, open chain with dipole decay or nearest-neighbour loss, full inversion.')
    ap.add_argument('--loss', choices=('free', 'nn'), default='free', help='free: free-space emission at spacing d (default); nn: nearest-neighbour correlated loss')
    ap.add_argument('--N', type=int, default=24, help='number of atoms (default 24)')
    ap.add_argument('--d', type=float, default=0.025, help='spacing in units of lambda_0 (default 0.025; d = 0: all-to-all decay, Gamma_nm = Gamma_0)')
    ap.add_argument('--tmax', type=float, default=100., help='final time Gamma_0 t (default 100)')
    ap.add_argument('--out', default='results', help='output folder (default results)')
    ap.add_argument('--tag', default='', help='optional suffix of the output file names')
    ap.add_argument('--overwrite', action='store_true', help='replace an existing result computed with another tmax')
    ap.add_argument('--check', action='store_true', help='compare the right-hand side with a direct evaluation at N = 6 and exit')
    a = ap.parse_args()
    if a.check:
        check()
    else:
        if a.N < 2 or not 0 < a.tmax < 1e12 or not 0 <= a.d < 1000:
            raise SystemExit('need N >= 2, 0 < tmax < 1e12 and 0 <= d < 1000')
        run(a.N, a.d, a.tmax, Path(a.out), a.tag, a.overwrite, a.loss)
