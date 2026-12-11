# SPDX-License-Identifier: MIT
"""Configuration sampling of the many-body rate equation, open chain.

If you use this code, please cite: A. N. Poddubny, Kinetics of many-body subradiance in atom chains with strong hopping
(preprint, 2026); MIT licence, see LICENSE in this folder.

Model: N two-level atoms in an open chain with spacing d, dipoles along the chain (decay matrix Gamma_nm of chain.py),
strong nearest-neighbour hopping, all atoms excited at tau = Gamma_0 t = 0.  At strong hopping the eigenstates are Slater
determinants |A> of the Jordan-Wigner fermions in the hopping modes psi_k(n), A = set of occupied modes, and the
probabilities P_A obey the rate equation
    dP_A/dtau = sum_A' (W_A'A P_A' - W_AA' P_A),
    W_AA' = sum_{n,m} (Gamma_nm/Gamma_0) <A|sigma_n^+|A'> <A'|sigma_m^-|A>        (rate of the jump A -> A').
The rate equation neglects the coherences between degenerate configurations (same number of fermions and energy, mostly
through pairs of modes k and pi - k, whose energies 2J cos k cancel), which the master equation keeps at any J; see the
preprint for their effect and for a fermion hopping between second neighbours that lifts many of the degeneracies.
It is solved by sampling trajectories of configurations.  Gamma = U diag(g) U^T gives independent decay channels
L_q = sqrt(g_q) sum_n U_nq sigma_n^-, and W_AA' = sum_q g_q |<A'|sum_n U_nq sigma_n^-|A>|^2.  In configuration A:
  * total rate K_A = sum_{n,m} Gamma_nm <A|sigma_n^+ sigma_m^-|A> (a Gaussian average, one determinant per pair n, m);
  * waiting time exponential with rate K_A; channel q chosen with probability <A|L_q^dag L_q|A>/K_A;
  * destination A' (one fermion fewer), target weight |<A'|sum_n U_nq sigma_n^-|A>|^2: an initial A' is drawn among the
    states obtained by removing one mode, then `--sweeps` sweeps of a Markov chain with that stationary weight (single-mode
    moves resampled exactly among all candidates of equal parity, plus Metropolis pair moves) bring it towards that weight;
    with finitely many sweeps the destinations are an approximation (--check tests it at N = 6).
    The amplitude <A'|sum_n w_n sigma_n^-|A> = sum_n w_n det[psi(n, A); (1 - 2 W_n)[A', A]], W_n = sum_{m<n} psi(m) psi(m)^T,
    is a sum of N determinants.
Averages over the jump times.  The channel and destination draws do not use the jump times, so a trajectory is a
sequence of configurations A_0 (all atoms excited), A_1, ..., A_J (A_j has N - j fermions; it ends with no fermion left or
with a configuration of K_A <= 1e-12, treated as dark: K_J = 0; since tmax < 1e6, the decay this neglects has a probability
below 1e-6), and, given this sequence, the waiting times are independent
and exponential with rates K_j = K_{A_j}.  The probability p_j(tau) that the trajectory is in A_j at time tau then follows from
    dp_0/dtau = -K_0 p_0,   dp_j/dtau = K_{j-1} p_{j-1} - K_j p_j   (0 < j <= J),   p_j(0) = delta_j0,
solved with non-negative matrices only (occupation_probs).  Each trajectory contributes n_exc(tau) = sum_j (N - j) p_j(tau),
R(tau) = sum_j K_j p_j(tau) (= -dn_exc/dtau of the same trajectory, the photon emission rate per Gamma_0) and
f_k(tau) = sum_j p_j(tau) [k in A_j].  For the same sampling of the sequences, these averages over the jump times have the same
expectation as the values in the configuration occupied at tau (e.g. K_A for R) and never a larger variance between
trajectories; K_A alone is dominated by rare short-lived bright configurations.  The sequence is therefore continued after
tmax until it ends.  The jump times are drawn but not used: the random numbers, and hence the sequences, are those of a
simulation in real time.
Outputs per time tau: n_exc = number of excitations (= number of fermions) and R, averaged over trajectories with their
standard errors; the running exponent tau R/n_exc; mean mode occupations f_k.  The --check option compares the sampled
n_exc and R with the rate equation solved exactly (all 2^N configurations) at N = 6.

Trajectory i uses the i-th child of numpy.random.SeedSequence([seed, N, round(1e6 d)]): results are reproducible for any
number of workers, and the first M trajectories of a longer run are the trajectories of the run with --ntraj M.

  python config_sampling.py [--N 24] [--d 0.025] [--ntraj 500] [--sweeps 48] [--tmax 100] [--seed 1] [--workers W] [--out results] [--tag TAG]
      -> <out>/config_N<N>_d<d>[_<tag>].npz and .txt (tau, n_exc, se, R, se, tau R/n_exc, se); during the run the trajectories done so far
         are saved in <out>/partial_config_N<N>_d<d>[_<tag>].npz, removed at the end
  python config_sampling.py --check [--sweeps 48]     (also: destinations of one jump at a spacing with degenerate channels)
"""
import os
for _k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import itertools
import math
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import chain

_G = {}


def time_grid(tmax):
    """tau = 0, 0.0025, ..., 0.2975, 0.3, 0.31, ..., 2.99, then 80 logarithmic points from 3 to tmax rounded to 0.01; points >= tmax dropped, tmax appended."""
    g = np.r_[np.arange(0, .3, .0025), np.arange(.3, 3.0, .01)]
    if tmax > 3:
        g = np.r_[g, np.round(np.geomspace(3., tmax, 80), 2)]
    g = np.round(g, 10)
    return np.unique(np.r_[g[g < tmax], tmax])


def setup(N, d):
    phi = chain.modes(N)
    W = np.zeros((N+1, N, N)); W[1:] = np.cumsum(phi[:, :, None]*phi[:, None, :], axis=0)
    G = chain.decay_matrix(N, d); g, U = parity_channels(G)
    _G.update(N=N, d=d, phi=phi, W=W, G=G, g=g, U=U, B=np.eye(N)[None]-2.*W[:N])


def parity_channels(G):
    """Eigenvalues g >= 0 (ascending) and orthonormal eigenvectors U of Gamma, each eigenvector even or odd under the mirror
    n -> N + 1 - n: Gamma depends on |n - m| only and commutes with the mirror, so it is diagonalized separately in the even
    and odd subspaces.  A single diagonalization could mix the two parities within a degenerate eigenvalue, while the
    destination moves of gibbs() keep the mirror parity of the configuration."""
    N = len(G); h = N//2; Qe = np.zeros((N, N-h)); Qo = np.zeros((N, h)); i = np.arange(h); r = np.sqrt(.5)
    Qe[i, i] = Qe[N-1-i, i] = r; Qo[i, i] = r; Qo[N-1-i, i] = -r
    if N % 2:
        Qe[h, h] = 1.
    ge, Ve = np.linalg.eigh(Qe.T@G@Qe); go, Vo = np.linalg.eigh(Qo.T@G@Qo)
    g = np.r_[ge, go]; U = np.c_[Qe@Ve, Qo@Vo]; o = np.argsort(g, kind='stable')
    return np.clip(g[o], 0., None), U[:, o]


def spin_corr(S):
    """Mm_nm = <A|sigma_n^+ sigma_m^-|A> for the Slater determinant of the modes S (indices nu - 1)."""
    N, phi = _G['N'], _G['phi']; P = phi[:, S]; C = P@P.T; Mm = np.diag(np.diag(C)).astype(float)
    for d in range(1, N):
        ii = np.arange(N-d); jj = ii+d; L = ii[:, None]+1+np.arange(d-1)[None, :]
        A = np.empty((len(ii), d, d))
        A[:, 0, 0] = C[ii, jj]
        if d > 1:
            A[:, 0, 1:] = C[ii[:, None], L]; A[:, 1:, 0] = C[L, jj[:, None]]
            A[:, 1:, 1:] = C[L[:, :, None], L[:, None, :]]-.5*np.eye(d-1)[None]
        v = (-2.)**(d-1)*np.linalg.det(A); Mm[ii, jj] = v; Mm[jj, ii] = v
    return Mm


def channel_rates(S):
    if len(S) == 0:
        return np.zeros(len(_G['g']))
    Mm = spin_corr(S); U = _G['U']; return np.clip(_G['g']*np.einsum('jq,jk,kq->q', U, Mm, U), 0., None)   # channels with g ~ 0 can come out at -1e-17


def amp(Sp, S, w):
    """<Sp| sum_n w_n sigma_n^- |S>."""
    N, phi = _G['N'], _G['phi']; n = len(S); A = np.empty((N, n, n)); A[:, 0, :] = phi[:, S]*w[:, None]
    if n > 1:
        A[:, 1:, :] = _G['B'][:, Sp][:, :, S]
    return np.linalg.det(A).sum()


def amps(cands, S, w, chunk=8):
    """amp() for a list of destinations, in chunks of `chunk` candidates (bounded memory)."""
    N, phi = _G['N'], _G['phi']; n = len(S); C = np.array(cands); out = np.empty(len(C)); first = (phi[:, S]*w[:, None])[None]
    Bs = _G['B'][:, :, S] if n > 1 else None
    for i in range(0, len(C), chunk):
        c = C[i:i+chunk]; A = np.empty((len(c), N, n, n)); A[:, :, 0, :] = first
        if n > 1:
            A[:, :, 1:, :] = np.transpose(Bs[:, c, :], (1, 0, 2, 3))
        out[i:i+len(c)] = np.linalg.det(A).sum(1)
    return out


def gibbs(Sp, S, w, rng, nsw, npair=10):
    """nsw sweeps of a Markov chain on the destinations Sp with stationary weight |amp(Sp, S, w)|^2.  Single moves: every empty mode b
    in turn, the candidates Sp and Sp with one occupied mode of the parity of b replaced by b, drawn exactly by their weights.  Pair moves:
    two empty modes b1, b2 receive two occupied modes t1, t2 (each moved by an odd step, or drawn uniformly from the opposite parity),
    Metropolis acceptance.  A single move replaces a mode by one of the same parity of nu, a pair move replaces two modes, each by one of
    the opposite parity; both keep the product of (-1)^(nu+1) over the occupied modes, i.e. the mirror parity of Sp, at its starting value.
    Destinations of other mirror parity have zero weight, since each channel L_q has definite parity under the mirror n -> N + 1 - n
    (Gamma_nm depends on |n - m| only; parity_channels chooses its eigenvectors U_q even or odd)."""
    N = _G['N']; npar = [(N+1)//2, N//2]; steps = np.arange(1, N, 2); ps = 1./steps**2; ps /= ps.sum()
    for _ in range(nsw):
        for b in rng.permutation(np.setdiff1d(np.arange(N), Sp)):
            occ = Sp[(Sp-b) % 2 == 0]; cands = [Sp]+[np.sort(np.where(Sp == a, b, Sp)) for a in occ]
            wt = amps(cands, S, w)**2; tot = wt.sum()
            if tot > 0:
                Sp = cands[rng.choice(len(cands), p=wt/tot)]
        empty = np.setdiff1d(np.arange(N), Sp)
        if len(empty) < 2:
            continue
        a = abs(amp(Sp, S, w))
        for _ in range(npair*len(empty)):
            i1, i2 = rng.choice(len(empty), 2, replace=False); b1, b2 = empty[i1], empty[i2]; ratio = 1.
            if rng.random() < .5:
                t1 = b1+rng.choice(steps, p=ps)*rng.choice((-1, 1)); t2 = b2+rng.choice(steps, p=ps)*rng.choice((-1, 1))
            else:
                t1 = 2*rng.integers(npar[1-b1 % 2])+(1-b1 % 2); t2 = 2*rng.integers(npar[1-b2 % 2])+(1-b2 % 2)
                ratio = npar[1-b1 % 2]*npar[1-b2 % 2]/(npar[b1 % 2]*npar[b2 % 2])
            if t1 == t2 or not (0 <= t1 < N and 0 <= t2 < N) or t1 in empty or t2 in empty:
                continue
            Sn = Sp.copy(); Sn[Sn == t1] = b1; Sn[Sn == t2] = b2; Sn.sort(); an = abs(amp(Sn, S, w))
            if a <= 0 or rng.random() < ratio*(an/a)**2:
                Sp = Sn; a = an; empty = empty.copy(); empty[i1] = t1; empty[i2] = t2
    return Sp


def start(S, Kq, w, rng):
    """Initial destination: one mode of S removed, drawn with weights |amp|^2; if all of these vanish, one removal plus one move of an
    occupied mode to an empty mode; last resort a random configuration with nonzero weight."""
    N = _G['N']; n = len(S); wt = np.array([amp(np.delete(S, i), S, w)**2 for i in range(n)])
    if wt.sum() > 1e-10*Kq:
        return np.delete(S, rng.choice(n, p=wt/wt.sum()))
    cands = []
    for i in range(n):
        S0 = np.delete(S, i); emp = np.setdiff1d(np.arange(N), S0)
        cands += [np.sort(np.where(S0 == a, b, S0)) for a in S0 for b in emp]
    if cands:
        wt = amps(cands, S, w)**2
        if wt.sum() > 1e-10*Kq:
            return cands[rng.choice(len(cands), p=wt/wt.sum())]
    for _ in range(100000):
        Sp = np.sort(rng.choice(N, n-1, replace=False))
        if amp(Sp, S, w)**2 > 1e-10*Kq:
            return Sp
    raise RuntimeError('no destination with nonzero weight found')


def traj(args):
    """One trajectory from full inversion, continued until it ends: the sequence of configurations A_0, A_1, ... with, for each, the number
    of excitations, the total rate K_A and the occupied modes (bit-packed).  The jump times are drawn (keeping the random sequence of
    a simulation in real time) but not returned: the averages over the jump times use the rates K_A only."""
    seed, N, d, nsw = args; rng = np.random.default_rng(seed)
    if _G.get('N') != N or _G.get('d') != d:
        setup(N, d)
    U = _G['U']; S = np.arange(N); ns = [N]; kq = channel_rates(S); Ks = [kq.sum()]
    occ = np.zeros(N, bool); occ[S] = True; Os = [np.packbits(occ)]
    while len(S) > 0:
        K = Ks[-1]
        if K <= 1e-12:
            break
        rng.exponential(1./K)                  # jump time: drawn before, and independently of, the channel and the destination
        q = rng.choice(len(kq), p=kq/K); w = U[:, q]
        Sp = start(S, kq[q]/_G['g'][q], w, rng)
        if len(S) > 1 and nsw:
            Sp = gibbs(Sp, S, w, rng, nsw)
        S = Sp; kq = channel_rates(S); ns.append(len(S)); Ks.append(kq.sum())
        occ = np.zeros(N, bool); occ[S] = True; Os.append(np.packbits(occ))
    return np.array(ns), np.array(Ks), np.array(Os)


def occupation_probs(K, tg):
    """p[i, j] = probability that a trajectory with the sequence of exit rates K_0, ..., K_J (K_J = 0) is in its j-th configuration at
    time tg[i], for independent exponential waiting times.  Between output times p -> exp(h M) p, M the bidiagonal rate matrix
    (dp_0/dtau = -K_0 p_0, dp_j/dtau = K_{j-1} p_{j-1} - K_j p_j).  exp(h M) = E^(2^s), E = exp(h M/2^s) with x = L h/2^s <= 1
    (L = max K), E = sum_m e^{-x} x^m/m! (I + M/L)^m cut at m = 25 (tail below 1e-25).  Every matrix in this computation is
    non-negative: no cancellation, equal or nearly equal rates need no special treatment, and the cost grows with log2(L h) only;
    the column sums are reset to 1 after each squaring, so the probability is conserved also for very long steps.  Against 50-digit matrix exponentials: 1e-12 for chains of up to 25 configurations with
    rates 1e-3 to 60 and tau <= 100, 4e-11 for rates 1e-10 to 80 and tau <= 1e4."""
    out = np.array(K, float); J = len(out); P = np.empty((len(tg), J)); p = np.zeros(J); p[0] = 1.; L = out.max(); t = 0.
    if out[-1] != 0:
        raise ValueError('the last configuration must be dark (K_J = 0)')
    B = np.eye(J)
    if L > 0:
        B[np.arange(J), np.arange(J)] -= out/L; B[np.arange(1, J), np.arange(J-1)] = out[:-1]/L
    for i, T in enumerate(tg):
        h = T-t
        if h > 0 and L > 0:
            s = max(0, int(np.ceil(np.log2(L*h)))); x = L*h/2.**s; w = np.exp(-x); E = w*np.eye(J); Bm = np.eye(J)
            for m in range(1, 26):
                Bm = B@Bm; w *= x/m; E += w*Bm
            for _ in range(s):
                E = E@E; E /= E.sum(0)                 # columns of exp(h M) sum to 1: keep it through the squaring
            p = E@p
        t = T; P[i] = p
    return P


def traj_on_grid(args):
    """One trajectory (traj) averaged over its jump times on the output times tg: n_exc[tau], R[tau] and the occupations f[tau, k]."""
    seed, N, d, nsw, tg = args; ns, Ks, Os = traj((seed, N, d, nsw))
    K = Ks.copy(); K[-1] = 0.                          # last configuration: no fermion left, or K_A <= 1e-12 treated as dark
    p = occupation_probs(K, tg)
    return p @ ns, p @ K, p @ np.unpackbits(Os, axis=1)[:, :N]


def averages(n, R, tg):
    """Means, standard errors and the running exponent tau R/n_exc (ratio of means; error from the linearized ratio)."""
    M = len(n); nm = n.mean(0); Rm = R.mean(0)

    def sd(x):                                        # scaled per time, so that values far below 1e-150 do not underflow when squared
        if M < 2:
            return np.full(x.shape[1], np.nan)
        c = np.abs(x).max(0); c[c == 0] = 1.
        return c*(x/c).std(0, ddof=1)/np.sqrt(M)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = Rm/nm; ex = tg*r; ex_se = tg*sd(R-r[None]*n)/nm
    return nm, sd(n), Rm, sd(R), ex, ex_se


def run(a):
    out = Path(a.out); stem = chain.result_stem(out, 'config', a.N, a.d, a.tag)
    partial = out/f'partial_{stem.name}.npz'          # file names of results start with config_, gge_ or compare_: no clash with a tag
    params = {'N': a.N, 'd': float(a.d), 'ntraj': a.ntraj, 'sweeps': a.sweeps, 'seed': a.seed, 'tmax': float(a.tmax)}
    chain.check_overwrite(f'{stem}.npz', params, a.overwrite); chain.check_overwrite(partial, params, a.overwrite)
    tg = time_grid(a.tmax); ss = np.random.SeedSequence([a.seed, a.N, int(round(1e6*a.d))]).spawn(a.ntraj); workers = min(a.workers, a.ntraj); t0 = time.time(); done = 0
    n = np.empty((a.ntraj, len(tg))); R = np.empty_like(n); fsum = np.zeros((len(tg), a.N))   # trajectories arrive in index order
    out.mkdir(parents=True, exist_ok=True)
    print(f'START configuration sampling, open chain N = {a.N}, d = {a.d:g} lambda_0, {a.ntraj} trajectories, {a.sweeps} sweeps per jump, tau up to {a.tmax:g}, '
          f'seed {a.seed}, {workers} worker processes, {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)

    def save(final):                                  # checkpoints go to partial_<name>.npz, the final result to <stem>.npz
        nm, nse, Rm, Rse, ex, exse = averages(n[:done], R[:done], tg)
        chain.save_atomic(f'{stem}.npz' if final else partial, lambda p: np.savez_compressed(p, tau=tg, n_exc=nm, n_exc_se=nse, R=Rm, R_se=Rse, running_exponent=ex, running_exponent_se=exse, f=fsum/done,
                            k=np.pi*np.arange(1, a.N+1)/(a.N+1), n_traj=n[:done], R_traj=R[:done], N=a.N, d=a.d, ntraj=a.ntraj, ntraj_done=done, sweeps=np.int64(a.sweeps), seed=np.int64(a.seed), tmax=float(a.tmax),
                            complete=final, trajectories_done=np.arange(a.ntraj) < done))
        return nm, nse, Rm, Rse, ex, exse

    step = max(1, a.ntraj//20)
    with Pool(workers) as pool:
        for i, (ni, Ri, fi) in enumerate(pool.imap(traj_on_grid, [(s, a.N, a.d, a.sweeps, tg) for s in ss])):
            n[i] = ni; R[i] = Ri; fsum += fi; done += 1
            if done % step == 0 or done == a.ntraj:
                el = time.time()-t0; save(False)
                print(f'  done {done}/{a.ntraj}, elapsed {el:.0f} s, remaining about {el*(a.ntraj-done)/done:.0f} s', flush=True)
    nm, nse, Rm, Rse, ex, exse = averages(n, R, tg)
    table = np.column_stack((tg, nm, nse, Rm, Rse, ex, exse))
    Path(f'{stem}.npz').unlink(missing_ok=True)       # the old .npz goes first: an interrupted replacement leaves a .txt without .npz
    chain.save_atomic(f'{stem}.txt', lambda p: np.savetxt(p, table, fmt=['%.12g']+['%.8g']*6,
               header=f'configuration sampling of the rate equation, open chain N = {a.N}, d = {a.d:g} lambda_0, dipoles along the chain, strong hopping, full inversion; '
                      f'{a.ntraj} trajectories, {a.sweeps} sweeps per jump, seed {a.seed}\n'
                      'tau = Gamma_0 t; n_exc = mean number of excitations, R = mean photon emission rate per Gamma_0 (each trajectory averaged over its jump times), running exponent tau R/n_exc; se = standard error\n'
                      'tau n_exc se R se tauR/n_exc se'))
    save(True)                                        # the .npz last: complete = True marks a finished pair .txt/.npz
    if os.path.exists(partial):
        os.unlink(partial)
    at1 = f'n_exc(1) = {np.interp(1, tg, nm):.4f} +- {np.interp(1, tg, nse):.4f}, ' if tg[-1] >= 1 else ''
    print(f'DONE N = {a.N}, d = {a.d:g}: {at1}n_exc({tg[-1]:.10g}) = {nm[-1]:.4f} +- {nse[-1]:.4f}; {time.time()-t0:.0f} s -> {stem}.npz, .txt', flush=True)


def _destination(args):
    """One jump from the configuration S0: channel and destination drawn as in traj (for check_destinations)."""
    seed, N, d, S0, nsw = args; rng = np.random.default_rng(seed)
    if _G.get('N') != N or _G.get('d') != d:
        setup(N, d)
    kq = channel_rates(S0); q = rng.choice(len(kq), p=kq/kq.sum()); w = _G['U'][:, q]; Sp = start(S0, kq[q]/_G['g'][q], w, rng)
    return tuple(gibbs(Sp, S0, w, rng, nsw)) if nsw else tuple(Sp)


def check_destinations(sweeps, workers, N=6, d=1.3406230073542704, S0=(1, 3, 4, 5), M=2000):
    """Sampled destinations of one jump against W_AA'/K_A, at a spacing where two decay channels are degenerate: the probability of
    destinations with an even sum of mode indices tests that the channels keep a definite mirror parity."""
    setup(N, d); S0 = np.array(S0); dests = [tuple(c) for c in itertools.combinations(range(N), len(S0)-1)]; W = np.zeros(len(dests))
    for q in range(N):
        if _G['g'][q] > 0:
            W += _G['g'][q]*np.array([amp(np.array(c), S0, _G['U'][:, q])**2 for c in dests])
    P = W/W.sum(); ev = np.array([sum(c) % 2 == 0 for c in dests]); pe = P[ev].sum()
    with Pool(max(1, workers)) as pool:
        got = pool.map(_destination, [(s, N, d, S0, sweeps) for s in np.random.SeedSequence([11, N]).spawn(M)])
    ps = np.mean([sum(c) % 2 == 0 for c in got]); z = abs(ps-pe)/max(np.sqrt(pe*(1-pe)/M), 1e-12)
    cnt = np.array([got.count(c) for c in dests]); e = M*P; use = e > 0; chi2 = ((cnt[use]-e[use])**2/e[use]).sum(); dof = use.sum()-1
    bad = cnt[~use].sum()                             # destinations of zero weight must never be drawn
    print(f'N = {N}, d = {d:.6g}, jumps from modes {tuple(S0.tolist())}: probability of an even sum of mode indices exact {pe:.4f}, '
          f'sampled {ps:.4f} ({M} jumps), |difference|/se = {z:.2f}; all {len(dests)} destinations: chi^2 = {chi2:.1f} for {dof} degrees of freedom', flush=True)
    return z < 4. and chi2 < dof+6.*np.sqrt(2.*dof) and bad == 0


def check(sweeps, workers, N=6, d=0.025, ntraj=2000):
    """Rate equation solved exactly (all 2^N configurations) against the sampling, tau <= 3."""
    setup(N, d); lev = [[tuple(c) for c in itertools.combinations(range(N), n)] for n in range(N+1)]; conf = {}
    for n in range(N+1):
        for c in lev[n]:
            conf[c] = len(conf)
    D = len(conf); Wm = np.zeros((D, D)); Kc = np.zeros(D); worst = 0.
    for n in range(1, N+1):
        for c in lev[n]:
            S = np.array(c); r = np.zeros(len(lev[n-1]))
            for q in range(N):
                if _G['g'][q] > 0:
                    r += _G['g'][q]*np.array([amp(np.array(cp, int), S, _G['U'][:, q])**2 for cp in lev[n-1]])
            Wm[[conf[cp] for cp in lev[n-1]], conf[c]] = r; K = channel_rates(S).sum(); Kc[conf[c]] = K; worst = max(worst, abs(r.sum()-K)/max(K, 1.))   # relative to max(K_A, Gamma_0): dark A have K_A = 0
    nn = np.array([len(c) for c in conf]); L = Wm-np.diag(Wm.sum(0)); dt = .05; tg = np.round(np.arange(0, 3.0001, dt), 10)
    lam = max(-L.diagonal().min(), 1e-300); x = lam*dt; B = np.eye(D)+L/lam; E = np.zeros((D, D)); Bm = np.eye(D); w = np.exp(-x)
    for m in range(int(x+10.*np.sqrt(x)+30.)):          # exp(dt L) as a series of non-negative matrices, as in occupation_probs
        E += w*Bm; Bm = B@Bm; w *= x/(m+1)
    p = np.zeros(D); p[conf[tuple(range(N))]] = 1.; P = []
    for _ in tg:
        P.append(p); p = E@p
    P = np.array(P); nd = P@nn; Rd = P@Kc                      # exact n_exc and photon rate R = sum_A P_A K_A
    print(f'N = {N}, d = {d:g}: sum over destinations of W_AA\' against K_A, worst difference relative to max(K_A, Gamma_0) {worst:.1e}; sampling {ntraj} trajectories, {sweeps} sweeps ...', flush=True)
    ss = np.random.SeedSequence([7, N]).spawn(ntraj)
    with Pool(max(1, workers)) as pool:
        res = pool.map(traj_on_grid, [(s, N, d, sweeps, tg) for s in ss])
    n = np.array([r[0] for r in res]); R = np.array([r[1] for r in res]); ok = worst < 1e-10
    tt = np.array([0., .5, 1., 3., 10., 30.])                 # occupation_probs with equal and nearly equal rates: Poisson probabilities
    p = occupation_probs([1., 1.+1e-15, 1., 1.-1e-15, 0.], tt); pe = np.array([tt**j*np.exp(-tt)/math.factorial(j) for j in range(4)]).T
    err = max(abs(p[:, :4]-pe).max(), abs(p.sum(1)-1.).max()); ok = ok and err < 1e-12
    print(f'occupation probabilities with equal and nearly equal rates against the Poisson law: largest difference {err:.1e}', flush=True)
    for name, x, ex in (('n_exc', n, nd), ('R', R, Rd)):
        xm = x.mean(0); se = x.std(0, ddof=1)/np.sqrt(len(x)); z = np.abs(xm-ex)[1:]/np.maximum(se[1:], 1e-12); ok = ok and z.max() < 4.
        print(f'sampled against exact {name}, 0 < tau <= 3: largest |difference|/se = {z.max():.2f}, mean {z.mean():.2f}; {name}(1) exact {np.interp(1, tg, ex):.4f}, '
              f'sampled {np.interp(1, tg, xm):.4f} +- {np.interp(1, tg, se):.4f}', flush=True)
    ok = check_destinations(sweeps, workers) and ok
    print('PASSED' if ok else 'FAILED', flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Configuration sampling of the many-body rate equation, open chain with dipole decay, full inversion.')
    ap.add_argument('--N', type=int, default=24, help='number of atoms (default 24)')
    ap.add_argument('--d', type=float, default=0.025, help='spacing in units of lambda_0 (default 0.025; d = 0: all-to-all decay, Gamma_nm = Gamma_0)')
    ap.add_argument('--ntraj', type=int, default=500, help='number of trajectories (default 500)')
    ap.add_argument('--sweeps', type=int, default=48, help='Markov-chain sweeps per jump (default 48)')
    ap.add_argument('--tmax', type=float, default=100., help='final time Gamma_0 t, below 1e6 (default 100)')
    ap.add_argument('--seed', type=int, default=1, help='seed (default 1)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)-1), help='worker processes (default: number of cores - 1)')
    ap.add_argument('--out', default='results', help='output folder (default results)')
    ap.add_argument('--tag', default='', help='optional suffix of the output file names')
    ap.add_argument('--overwrite', action='store_true', help='replace an existing result computed with other ntraj, sweeps, seed or tmax')
    ap.add_argument('--check', action='store_true', help='compare with the exact rate equation at N = 6 and exit')
    a = ap.parse_args()
    if not 0 <= a.sweeps <= 10**6 or not 1 <= a.workers <= 4096:
        raise SystemExit('need 0 <= sweeps <= 1e6 and 1 <= workers <= 4096')
    if a.check:
        check(a.sweeps, a.workers)
    else:
        if not 2 <= a.N <= 1000 or not 1 <= a.ntraj <= 10**8 or not 0 < a.tmax < 1e6 or not 0 <= a.seed < 2**63 or not 0 <= a.d < 1000:
            raise SystemExit('need 2 <= N <= 1000, 1 <= ntraj <= 1e8, 0 < tmax < 1e6, 0 <= seed < 2^63, 0 <= d < 1000')
        run(a)
