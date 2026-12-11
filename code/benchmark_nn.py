# SPDX-License-Identifier: MIT
"""Benchmark of gge_open.py --loss nn: exact quantum-jump trajectories of the spin chain at finite hopping J.

If you use this code, please cite: A. N. Poddubny, Kinetics of many-body subradiance in atom chains with strong hopping
(preprint, 2026), the paper that introduced these trajectories, A. Pocklington and A. A. Clerk, PRX Quantum 6, 030349
(2025), and R. Daraban et al., arXiv:2605.16494 (2026), on the same model.  MIT licence, see LICENSE in this folder.

Same system as gge_open.py --loss nn: open chain of N two-level atoms, all excited at tau = Gamma_0 t = 0, hopping
H = J sum_n (sigma_n^+ sigma_{n+1}^- + h.c.) and nearest-neighbour correlated loss with the jump operators
L_j = sqrt(Gamma_0/2) (sigma_j^- + sigma_{j+1}^-), j = 1..N-1 (chain.py).  For these jump operators the quantum-jump
trajectories stay Slater determinants of the Jordan-Wigner fermions, as shown by Pocklington and Clerk, PRX Quantum 6,
030349 (2025); this program samples them exactly at finite J (no strong-hopping approximation), and the mean number of
excitations is compared with the GGE kinetic equation by compare.py --loss nn.

The GGE kinetic equation is not the limit J -> infinity of these trajectories.  Configurations of the hopping modes with the
same number of fermions and the same energy are degenerate (mostly through pairs of modes k and pi - k, whose energies
2J cos k cancel); a jump populates such configurations coherently and the trajectories keep these coherences at any J,
whereas the GGE, built from the mode occupations alone, drops them, as does the rate equation of config_sampling.py.
The option --J2f lifts many of the degeneracies with an additional fermion hopping between second neighbours,
J_2f = (value of --J2f) x J,
    H_2 = J_2f [sum_{n=1}^{N-2} (c_n^dag c_{n+2} + h.c.) - c_1^dag c_1 - c_N^dag c_N]
        = J_2f [sum_{n=1}^{N-2} (sigma_n^+ (1 - 2 sigma_{n+1}^+ sigma_{n+1}^-) sigma_{n+2}^- + h.c.) - sigma_1^+ sigma_1^- - sigma_N^+ sigma_N^-];
the two end-site terms keep the hopping modes sin(pi nu n/(N+1)) of gge_open.py exact, with energies 2J cos k + 2J_2f cos 2k.
Some many-body degeneracies survive this hopping.  For N = 24 the largest difference of n_exc between the GGE and the
trajectories up to tau = 100 is about 2 % at J = 100 Gamma_0, J_2f = 0 (504 000 trajectories), and about 1 % at
J = 1000 Gamma_0, J_2f = 0.01 J (200 000 trajectories); at J = 100 Gamma_0 the splittings of J_2f = 0.01 J between exchanged pairs of modes, about 0.25 to
8 Gamma_0, leave some pairs split by less than their decay rates, of order Gamma_0.

A trajectory with n excitations is an N x n matrix Q of orbitals.  Between jumps Q evolves with the non-Hermitian generator
    A = -i h - (1/2) sum_j b_j b_j^T,   h_{n,n+1} = h_{n+1,n} = J,   b_j = (e_j + e_{j+1})/sqrt(2),
(with --J2f also h_{n,n+2} = h_{n+2,n} = J_2f and h_{11} = h_{NN} = -J_2f),
and the probability of no jump up to time t is det(Q(t)^dag Q(t)).  At a jump the bond j is chosen with probability
proportional to the rate |b_j^T Q|^2 (Q orthonormal), the orbital along the conjugate of b_j^T Q is removed, and the
Jordan-Wigner string of sigma_j^- + sigma_{j+1}^- multiplies the rows 1..j of Q by -1.

  python benchmark_nn.py [--N 24] [--J 100] [--J2f 0] [--ntraj 20000] [--tmax 100] [--seed 1] [--workers W] [--out results] [--tag TAG]
      -> <out>/traj_N<N>_J<J>[_J2f<J2f>]_nn[_<tag>].npz (tau, n_exc, n_exc_se, n per trajectory) and .txt (tau, n_exc, se)
  python benchmark_nn.py --check      (trajectories against the master equation of the spins solved exactly, N = 4 and N = 5 with J_2f)
Trajectory i uses the i-th child of numpy.random.SeedSequence(seed): the first M trajectories of a longer run are the
trajectories of the run with --ntraj M.  Output times: tau = 0 and 160 logarithmic points from 0.01 to tmax.
"""
import os
for _k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import linalg
from scipy.optimize import brentq
import chain

_W = {}


def hopping(N, J, J2f=0.):
    """Single-particle hopping matrix h (N x N): J between neighbours; with J2f, J2f J between second neighbours and -J2f J on the end sites."""
    h = np.diag(np.full(N-1, float(J)), 1)
    if J2f:
        h = h+np.diag(np.full(N-2, J2f*J), 2)
    h = h+h.T
    if J2f:
        h[0, 0] -= J2f*J; h[-1, -1] -= J2f*J
    return h


def generator(N, J, J2f=0.):
    """A = -i h - (1/2) sum_j b_j b_j^T (N x N)."""
    return -1j*hopping(N, J, J2f)-.5*chain.decay_matrix_nn(N)


class Evolution:
    """Q(t) = exp(t A) Q(0), from the eigenvectors of A, or from scipy expm when they are ill-conditioned."""
    def __init__(self, N, J, J2f=0.):
        self.A = generator(N, J, J2f); self.val, self.vec = linalg.eig(self.A)
        self.inv = linalg.inv(self.vec) if np.linalg.cond(self.vec) < 1e4 else None

    def propagator(self, Q):
        if self.inv is None:
            return lambda dt: linalg.expm(dt*self.A)@Q
        c = self.inv@Q
        return lambda dt: self.vec@(np.exp(dt*self.val)[:, None]*c)


def log_survival(Q):
    """ln det(Q^dag Q), from the diagonal of the triangular factor of Q."""
    if Q.shape[1] == 1:
        x = np.vdot(Q, Q).real
        return np.log(x) if x > 0 else -np.inf
    dg = np.abs(np.diag(np.linalg.qr(Q, mode='r')))
    return -np.inf if np.any(dg == 0) else 2*np.log(dg).sum()


def next_jump(advance, rate0, remaining, target):
    """Time dt of the next jump: ln det(Q^dag Q)(dt) = -target (target = -ln U); inf if none before the end of the grid."""
    def res(dt):
        return target if dt == 0 else target+log_survival(advance(dt))
    b = min(target/rate0, remaining) if rate0 > 0 else remaining
    while True:
        if res(b) <= 0:
            return brentq(res, 0, b, xtol=2e-13, rtol=2e-14)
        if b == remaining:
            return np.inf
        b = min(2*b, remaining)


def bond_rates(Q):
    s = Q[:-1]+Q[1:]
    return .5*np.einsum('ij,ij->i', s.conj(), s).real


def jump(Q, j):
    """Remove the orbital along the conjugate of b_j^T Q (Householder reflection onto the last column), then the string."""
    v = (Q[j]+Q[j+1]).conj(); L = np.linalg.norm(v); last = v[-1]
    v[-1] += L*(last/abs(last) if last != 0 else 1); v /= np.linalg.norm(v)
    K = Q[:, :-1]-2*np.outer(Q@v, v[:-1].conj())
    K[:j+1] *= -1
    return K


def trajectory(ev, N, grid, rng):
    """Number of excitations of one trajectory at the times grid."""
    Q = np.eye(N, dtype=complex); n = np.zeros(len(grid), dtype=np.int32); now = 0.; start = 0
    while start < len(grid) and Q.shape[1]:
        cnt = Q.shape[1]; adv = ev.propagator(Q); target = rng.exponential()
        if cnt == N:                                   # full inversion: rate sum_n Gamma_nn = N - 1, no evolution of the state
            dt = target/(N-1)
        else:
            dt = next_jump(adv, bond_rates(Q).sum(), grid[-1]-now, target)
        stop = np.searchsorted(grid, now+dt, side='left'); n[start:stop] = cnt
        if stop == len(grid) or cnt == 1:
            break
        if cnt < N:
            Q, _ = np.linalg.qr(adv(dt))
        c = np.cumsum(bond_rates(Q)); j = c.searchsorted(min(rng.random()*c[-1], np.nextafter(c[-1], 0.)), side='right')
        Q = jump(Q, j); now += dt; start = stop
    return n


def _init(N, J, J2f, grid):
    _W.update(ev=Evolution(N, J, J2f), N=N, grid=grid)


def _one(task):
    i, seed = task
    return i, trajectory(_W['ev'], _W['N'], _W['grid'], np.random.default_rng(seed))


def sample(N, J, M, grid, seed, workers, progress=True, J2f=0.):
    ns = np.empty((M, len(grid)), dtype=np.int32); t0 = time.time(); step = max(1, M//20)
    with Pool(min(workers, M), initializer=_init, initargs=(N, J, J2f, grid)) as pool:
        for k, (i, n) in enumerate(pool.imap_unordered(_one, enumerate(np.random.SeedSequence(seed).spawn(M))), 1):
            ns[i] = n
            if progress and (k % step == 0 or k == M):
                el = time.time()-t0; print(f'  done {k}/{M}, elapsed {el:.0f} s, remaining about {el*(M-k)/k:.0f} s', flush=True)
    return ns


def mean_se(ns):
    return ns.mean(0), (ns.std(0, ddof=1)/np.sqrt(len(ns)) if len(ns) > 1 else np.full(ns.shape[1], np.nan))


def traj_stem(out, N, J, tag='', J2f=0.):
    """<out>/traj_N<N>_J<J>[_J2f<J2f>]_nn[_<tag>] (tag checked as in chain.result_stem)."""
    chain.result_stem(out, 'traj', N, 0., tag, 'nn')
    return Path(out)/(f'traj_N{N}_J{float(J)+0.0!r}' + (f'_J2f{float(J2f)!r}' if J2f else '') + '_nn' + (f'_{tag}' if tag else ''))


def run(a):
    out = Path(a.out); stem = traj_stem(out, a.N, a.J, a.tag, a.J2f)
    chain.check_overwrite(f'{stem}.npz', {'N': a.N, 'J': float(a.J), 'J2f': float(a.J2f), 'ntraj': a.ntraj, 'seed': a.seed, 'tmax': float(a.tmax)}, a.overwrite)
    grid = np.r_[0., np.geomspace(.01, a.tmax, 160)]; t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    print(f'START quantum-jump trajectories, open chain N = {a.N}, nearest-neighbour correlated loss, J = {a.J:g} Gamma_0, J_2f = {a.J2f:g} J, {a.ntraj} trajectories, '
          f'tau up to {a.tmax:g}, seed {a.seed}, {min(a.workers, a.ntraj)} worker processes, {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
    ns = sample(a.N, a.J, a.ntraj, grid, a.seed, a.workers, J2f=a.J2f); m, se = mean_se(ns)
    Path(f'{stem}.npz').unlink(missing_ok=True)       # the old .npz goes first: an interrupted replacement leaves a .txt without .npz
    chain.save_atomic(f'{stem}.txt', lambda p: np.savetxt(p, np.column_stack((grid, m, se)), fmt='%.10g',
                   header=f'quantum-jump trajectories of the spin chain, open chain N = {a.N}, nearest-neighbour correlated loss, J = {a.J:g} Gamma_0, J_2f = {a.J2f:g} J, '
                          f'full inversion; {a.ntraj} trajectories, seed {a.seed}\ntau = Gamma_0 t; n_exc = mean number of excitations; se = standard error\ntau n_exc se'))
    chain.save_atomic(f'{stem}.npz', lambda p: np.savez_compressed(p, tau=grid, n_exc=m, n_exc_se=se, n_traj=ns, N=a.N, J=float(a.J), J2f=float(a.J2f), loss='nn', ntraj=a.ntraj,
                                                                    seed=np.int64(a.seed), tmax=float(a.tmax), complete=True))
    at1 = f'n_exc(1) = {np.interp(1, grid, m):.4f} +- {np.interp(1, grid, se):.4f}, ' if grid[-1] >= 1 else ''
    print(f'DONE N = {a.N}, J = {a.J:g}, J_2f = {a.J2f:g} J: {at1}n_exc({a.tmax:g}) = {m[-1]:.4f} +- {se[-1]:.4f}; '
          f'{time.time()-t0:.0f} s -> {stem}.npz, .txt', flush=True)


def master_equation(N, J, grid, J2f=0.):
    """n_exc(tau) from the master equation of the N spins (with H_2 of --J2f), d rho/dtau = -i[H, rho] + sum_j (L_j rho L_j^dag - {L_j^dag L_j, rho}/2), solved exactly."""
    from scipy import sparse
    from scipy.sparse.linalg import expm_multiply
    D = 2**N; s = np.arange(D); low = []
    for j in range(N):                                 # sigma_j^-: bit j set -> cleared
        e = s[(s >> j) & 1 == 1]; low.append(sparse.csr_matrix((np.ones(len(e)), (e ^ (1 << j), e)), shape=(D, D)))
    H = sparse.csr_matrix((D, D)); LL = H.copy(); rec = sparse.csr_matrix((D*D, D*D))
    for l, r in zip(low, low[1:]):                     # the sign of the Jordan-Wigner string does not enter the spin operators
        H = H+J*(l.T@r+r.T@l); L = (l+r)/np.sqrt(2); LL = LL+L.T@L; rec = rec+sparse.kron(L, L, format='csr')
    if J2f:                                            # H_2: sigma_n^+ (1 - 2 n_{n+1}) sigma_{n+2}^- + h.c., and -n_1 - n_N
        for n in range(N-2):
            P = sparse.diags(1.-2.*((s >> (n+1)) & 1)); T = low[n].T@P@low[n+2]; H = H+J2f*J*(T+T.T)
        H = H-J2f*J*(low[0].T@low[0]+low[-1].T@low[-1])
    A = -1j*H-LL/2; I = sparse.eye(D, format='csr'); G = sparse.kron(I, A)+sparse.kron(A.conj(), I)+rec
    rho = np.zeros(D*D, complex); rho[-1] = 1.; pop = np.array([bin(int(x)).count('1') for x in s]); out = []; tp = 0.
    for t in grid:
        if t > tp:
            rho = expm_multiply((t-tp)*G, rho)
        out.append(rho[::D+1].real@pop); tp = t
    return np.array(out)


def check(workers, M=10000):
    """Sampled n_exc against the master equation of the spins (finite J, where the string sign matters): N = 4, and N = 5 with J_2f."""
    grid = np.r_[0., np.geomspace(.01, 20., 60)]; ok = True
    for N, J, J2f in ((4, 2., 0.), (5, 2., 1.)):   # at N = 5 the parity factor of H_2 changes n_exc by up to 0.09: the check tests it
        ex = master_equation(N, J, grid, J2f)
        m, se = mean_se(sample(N, J, M, grid, 3, workers, progress=False, J2f=J2f)); z = np.abs(m-ex)[1:]/np.maximum(se[1:], 1e-12)
        ok = ok and z.max() < 4.
        print(f'N = {N}, J = {J:g}, J_2f = {J2f:g} J, {M} trajectories against the exact master equation, 0 < tau <= 20: largest |difference|/se = {z.max():.2f}, '
              f'mean {z.mean():.2f}; n_exc(1) exact {np.interp(1, grid, ex):.4f}, sampled {np.interp(1, grid, m):.4f} +- {np.interp(1, grid, se):.4f}', flush=True)
    print('PASSED' if ok else 'FAILED', flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Quantum-jump trajectories of the open chain with nearest-neighbour correlated loss at finite hopping J (benchmark of gge_open.py --loss nn).')
    ap.add_argument('--N', type=int, default=24, help='number of atoms (default 24)')
    ap.add_argument('--J', type=float, default=100., help='hopping J in units of Gamma_0 (default 100)')
    ap.add_argument('--J2f', type=float, default=0., help='fermion hopping between second neighbours in units of J, lifting many of the degeneracies (default 0)')
    ap.add_argument('--ntraj', type=int, default=20000, help='number of trajectories (default 20000)')
    ap.add_argument('--tmax', type=float, default=100., help='final time Gamma_0 t (default 100)')
    ap.add_argument('--seed', type=int, default=1, help='seed (default 1)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)-1), help='worker processes (default: number of cores - 1)')
    ap.add_argument('--out', default='results', help='output folder (default results)')
    ap.add_argument('--tag', default='', help='optional suffix of the output file names')
    ap.add_argument('--overwrite', action='store_true', help='replace an existing result computed with other ntraj, seed or tmax')
    ap.add_argument('--check', action='store_true', help='compare with the exact master equation at N = 4 and 5 and exit')
    a = ap.parse_args()
    if not 1 <= a.workers <= 4096:
        raise SystemExit('need 1 <= workers <= 4096')
    if a.check:
        check(a.workers)
    else:
        if not 2 <= a.N <= 1000 or not 1 <= a.ntraj <= 10**8 or not 0.01 < a.tmax < 1e6 or not 0 <= a.seed < 2**63 or not 0 < abs(a.J) < 1e6 or not abs(a.J2f) <= 1:
            raise SystemExit('need 2 <= N <= 1000, 1 <= ntraj <= 1e8, 0.01 < tmax < 1e6, 0 <= seed < 2^63, 0 < |J| < 1e6, |J2f| <= 1')
        run(a)
