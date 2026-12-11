# SPDX-License-Identifier: MIT
"""Open chain of N two-level atoms: decay matrices and hopping modes (shared by all programs of this folder).

If you use this code, please cite: A. N. Poddubny, Kinetics of many-body subradiance in atom chains with strong hopping
(preprint, 2026); MIT licence, see LICENSE in this folder.

Atoms at positions x_n = n d (n = 1..N) along the chain axis, transition dipoles along the axis.  Collective decay matrix
in units of the single-atom rate Gamma_0,
    Gamma_nm / Gamma_0 = 3 (sin phi_nm - phi_nm cos phi_nm) / phi_nm^3,   phi_nm = 2 pi d |n - m| / lambda_0   (n != m),
    Gamma_nn / Gamma_0 = 1.
Nearest-neighbour correlated loss (option --loss nn; the model studied by A. Pocklington and A. A. Clerk, PRX Quantum 6, 030349 (2025),
and R. Daraban et al., arXiv:2605.16494 (2026)), jump operators L_j = sqrt(Gamma_0/2) (sigma_j^- + sigma_{j+1}^-), j = 1..N-1:
    sum_j L_j^dag L_j = Gamma_0 sum_nm Gamma_nm sigma_n^+ sigma_m^-,   Gamma_nn = 1 (1/2 at the two end sites),   Gamma_{n,n+-1} = 1/2,
all other Gamma_nm = 0.
Strong nearest-neighbour hopping: after the Jordan-Wigner transformation the eigenstates are Slater determinants of the
standing waves
    psi_k(n) = sqrt(2/(N+1)) sin(k n),   k = pi nu/(N+1),   nu = 1..N.
"""
import os
import secrets
from pathlib import Path
import numpy as np


def decay_matrix(N, d):
    """Gamma_nm/Gamma_0 for N atoms with spacing d (in units of lambda_0), dipoles along the chain; d = 0: all-to-all decay, Gamma_nm = Gamma_0."""
    if N < 1 or not 0 <= d < np.inf:
        raise ValueError('need N >= 1 and finite d >= 0')
    phi = 2*np.pi*d*np.abs(np.arange(N)[:, None]-np.arange(N)[None, :])
    with np.errstate(divide='ignore', invalid='ignore'):
        G = 3.*(np.sin(phi)-phi*np.cos(phi))/phi**3
    # phi < 0.1: Taylor series, 3 (sin x - x cos x)/x^3 = 1 - x^2/10 + x^4/280 - x^6/15120 + x^8/1330560 - ... (next term below 1e-18),
    # avoids the cancellation in the numerator at very small spacing
    small = phi < 0.1; s = phi[small]**2
    G[small] = 1-s/10+s**2/280-s**3/15120+s**4/1330560
    np.fill_diagonal(G, 1.)
    return G


def decay_matrix_nn(N):
    """Gamma_nm/Gamma_0 of the nearest-neighbour correlated loss: sum over the bonds j of b_j b_j^T, b_j = (e_j + e_{j+1})/sqrt(2)."""
    if N < 2:
        raise ValueError('need N >= 2')
    G = np.zeros((N, N)); j = np.arange(N-1)
    G[j, j] += .5; G[j+1, j+1] += .5; G[j, j+1] = G[j+1, j] = .5
    return G


def decay(N, d, loss):
    """Decay matrix of the model: loss = 'free' (free-space emission at spacing d) or 'nn' (nearest-neighbour correlated loss, d unused)."""
    return decay_matrix_nn(N) if loss == 'nn' else decay_matrix(N, d)


def modes(N):
    """V[n-1, nu-1] = psi_k(n), k = pi nu/(N+1): orthogonal, symmetric N x N matrix."""
    j = np.arange(1, N+1)
    return np.sqrt(2./(N+1))*np.sin(np.pi*np.outer(j, j)/(N+1))


def result_stem(out, kind, N, d, tag='', loss='free'):
    """Output path without extension: <out>/<kind>_N<N>_d<d>[_<tag>], or <out>/<kind>_N<N>_nn[_<tag>] for the nearest-neighbour loss;
    tag: at most 64 characters, letters, digits, '.', '_' and '-' only."""
    if tag and (len(tag) > 64 or not all((ch.isascii() and ch.isalnum()) or ch in '._-' for ch in tag)):
        raise SystemExit('--tag: at most 64 characters, only letters, digits, ".", "_" and "-"')
    return Path(out)/(f'{kind}_N{N}_' + ('nn' if loss == 'nn' else f'd{float(d)+0.0!r}') + (f'_{tag}' if tag else ''))


def check_overwrite(npz, params, overwrite):
    """Refuse to replace an existing result computed with other parameters (params: dict of scalars stored in the .npz), or a .txt
    left without its .npz (the .npz is written last), unless overwrite."""
    if overwrite:
        return
    if not Path(npz).is_file():
        txt = Path(npz).with_suffix('.txt')
        if txt.is_file():
            raise SystemExit(f'{txt} exists without {Path(npz).name} (an unfinished or unknown run): choose another --tag or --out, or pass --overwrite')
        return
    try:
        with np.load(npz) as z:
            old = {k: z[k].item() for k in params if k in z.files}
    except Exception:
        old = {}
    if old != params:
        raise SystemExit(f'{npz} exists and was computed with {old or "other or unknown parameters"} instead of {params}: '
                         'choose another --tag or --out, or pass --overwrite')


def save_atomic(path, write):
    """write(fh) into a new, uniquely named file in the folder of path, then rename it to path: an existing file or link at path is
    replaced as a directory entry, never written through, and concurrent runs never share the temporary file.  The file is created
    exclusively with mode 0o666 minus the umask, as a file created normally."""
    path = Path(path); tmp = path.parent/f'tmp_{secrets.token_hex(8)}{path.suffix}'; done = False
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o666)
    try:
        with os.fdopen(fd, 'wb') as fh:
            write(fh)
        os.replace(tmp, path); done = True
    finally:
        if not done:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
