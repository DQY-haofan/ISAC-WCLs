#!/usr/bin/env python3
"""
EIT-ISAC WCL Paper — Figure Generation v6
==========================================
v6 changes from v5:
  - Fig 1 redesigned: two subplots (a) EMCF+Szegő, (b) η vs density
  - Removed inset, page-width layout (7 in × 2.4 in)
  - Cleaner annotations, less clutter

Usage:
  python eit_run_all_v6_local.py          # run all
  python eit_run_all_v6_local.py --fig 1  # run only Fig 1

Author: Haofan Dong, Cambridge IoE Group
Date:   2026-03-03
"""

import numpy as np
from numpy import sin, cos, sinh, sqrt, pi, log, log10
from numpy.linalg import eigvalsh, inv
from scipy.linalg import toeplitz
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os, sys, warnings, time
warnings.filterwarnings('ignore')

# =====================================================================
# Output directory
# =====================================================================
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'EIT-ISAC')
os.makedirs(OUTDIR, exist_ok=True)

# =====================================================================
# Global plot style — IEEE WCL
# =====================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 12,
    'legend.fontsize': 8,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'lines.linewidth': 1.6,
    'lines.markersize': 5,
    'figure.dpi': 150,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'text.usetex': False,
    'mathtext.fontset': 'stix',
})

# =====================================================================
# Common parameters
# =====================================================================
LAM        = 0.0857
K0         = 2*pi/LAM
SIGMA2     = 1.0
APERTURE   = 8 * LAM
MU_DEFAULT = np.array([5.0, 0.0, 10.0])

D_OVER_LAM = np.array([0.50, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.08, 0.05])
LAM_OVER_D = 1.0 / D_OVER_LAM


# =====================================================================
# EMCF Channel Model
# =====================================================================
def f0(beta):
    beta = np.asarray(beta, dtype=complex)
    out = np.ones_like(beta, dtype=complex)
    m = np.abs(beta) > 1e-12
    out[m] = 2 * np.sin(beta[m]) / beta[m]
    return out

def f2(beta):
    beta = np.asarray(beta, dtype=complex)
    out = (2.0/3.0) * np.ones_like(beta, dtype=complex)
    m = np.abs(beta) > 1e-12
    b = beta[m]
    out[m] = 2*(b**2*np.sin(b) + 2*b*np.cos(b) - 2*np.sin(b)) / b**3
    return out

def emcf_r_phys(delta_x, mu_vec, sigma2, k0):
    delta_x = np.asarray(delta_x, dtype=float)
    mu_x, mu_y, mu_z = mu_vec
    kappa = sqrt(mu_x**2 + mu_y**2 + mu_z**2)
    Ck = sinh(kappa)/kappa if kappa > 1e-12 else 1.0
    wx = k0*delta_x - 1j*mu_x
    wy = -1j*mu_y * np.ones_like(delta_x)
    wz = -1j*mu_z * np.ones_like(delta_x)
    w_sq = wx**2 + wy**2 + wz**2
    w_norm = np.sqrt(w_sq)
    w_hat_y = wy / w_norm
    F0 = f0(w_norm)
    F2 = f2(w_norm)
    r_val = (sigma2/Ck) * (1.0/8.0) * (
        (F0 + F2) + (F0 - 3*F2) * w_hat_y**2
    )
    return r_val

def build_Rh(N, d, mu_vec, sigma2, lam):
    k0 = 2*pi/lam
    deltas = np.arange(N) * d
    r_vec = emcf_r_phys(deltas, mu_vec, sigma2, k0)
    Rh = toeplitz(r_vec, np.conj(r_vec))
    return Rh


# =====================================================================
# Fisher Information
# =====================================================================
def compute_FIM_sigma2(Rh, sigma_n2, sigma2):
    eigs = np.maximum(eigvalsh(Rh), 0)
    return np.sum((eigs/(eigs + sigma_n2))**2) / sigma2**2

def compute_FIM_iid(N, sigma2, sigma_n2):
    return N * (sigma2/(sigma2 + sigma_n2))**2 / sigma2**2

def compute_FIM_mu_x_numerical(N, d, mu_vec, sigma2, sigma_n2, lam, eps=1e-4):
    mu_p = mu_vec.copy(); mu_p[0] += eps
    mu_m = mu_vec.copy(); mu_m[0] -= eps
    Rh   = build_Rh(N, d, mu_vec, sigma2, lam)
    Rh_p = build_Rh(N, d, mu_p,   sigma2, lam)
    Rh_m = build_Rh(N, d, mu_m,   sigma2, lam)
    dRh = (Rh_p - Rh_m) / (2*eps)
    Ry_inv = inv(Rh + sigma_n2*np.eye(N))
    M = Ry_inv @ dRh
    return np.real(np.trace(M @ M))


# =====================================================================
# PSD & Szegő limit
# =====================================================================
def compute_psd(d, mu_vec, sigma2, lam, n_omega=2048):
    """PSD via FFT (vectorized, replaces Python for-loop)."""
    k0 = 2*pi/lam
    N_lag = 512
    deltas_phys = np.arange(N_lag) * d
    r_vec = emcf_r_phys(deltas_phys, mu_vec, sigma2, k0)
    r_full = np.zeros(n_omega, dtype=complex)
    r_full[:N_lag] = r_vec
    r_full[-N_lag+1:] = np.conj(r_vec[1:][::-1])
    S_raw = np.real(np.fft.fft(r_full))
    S_raw = np.maximum(S_raw, 0.0)
    S_h = np.fft.fftshift(S_raw)
    omega = np.linspace(-pi, pi, n_omega, endpoint=False)
    return omega, S_h

def szego_integral_sigma2(d, mu_vec, sigma2, sigma_n2, lam):
    omega, S_h = compute_psd(d, mu_vec, sigma2, lam)
    S_h = np.maximum(S_h, 0.0)
    S_y = S_h + sigma_n2
    S_dot = S_h / sigma2
    integrand = (S_dot / S_y)**2
    d_omega = omega[1] - omega[0]
    return np.sum(integrand) * d_omega / (2*pi)


# =====================================================================
# Monte Carlo Engine — all pre-decomposed, no per-call eigh/inv
# =====================================================================
def precompute_chol(Rh, sigma_n2):
    """Pre-compute sqrt factors for fast MC sampling.
    Returns L_y (for y~CN(0,Ry)), L_h (for h~CN(0,Rh))."""
    N = Rh.shape[0]
    eig_h, vec_h = np.linalg.eigh(Rh)
    eig_h = np.maximum(eig_h, 1e-12)
    L_h = vec_h * np.sqrt(eig_h)  # N×N, each col scaled

    eig_y = eig_h + sigma_n2
    L_y = vec_h * np.sqrt(eig_y)
    return L_h, L_y

def generate_snapshots_fast(T, L_y, N):
    """T snapshots using pre-computed L_y."""
    Z = (np.random.randn(N, T) + 1j*np.random.randn(N, T)) / sqrt(2)
    return L_y @ Z

def generate_h_and_y_fast(L_h, sigma_n2, N):
    """One (h, y) pair using pre-computed L_h."""
    z = (np.random.randn(N) + 1j*np.random.randn(N)) / sqrt(2)
    h = L_h @ z
    n = sqrt(sigma_n2/2)*(np.random.randn(N) + 1j*np.random.randn(N))
    return h, h + n

def ml_estimate_sigma2_emcf(Y, eig_vals_unit, U, sigma_n2, s2_grid):
    """
    Fast ML estimator using pre-computed eigendecomposition.
    Avoids all N×N matrix operations in the hot path.
    """
    N, T = Y.shape
    # Rotate Y into eigenbasis: O(N²·T) instead of O(N³)
    UhY = U.conj().T @ Y                          # (N, T)
    D = np.real(np.sum(UhY * np.conj(UhY), axis=1)) / T  # (N,) = diag(U^H Ŝ U)

    # Vectorized grid search: O(N × |grid|)
    lam = eig_vals_unit[np.newaxis, :]         # (1, N)
    s2g = s2_grid[:, np.newaxis]               # (G, 1)
    ry_eig = s2g * lam + sigma_n2              # (G, N)
    log_det = np.sum(np.log(ry_eig), axis=1)   # (G,)
    tr_inv  = np.sum(D[np.newaxis, :] / ry_eig, axis=1)  # (G,)
    ll = -T * (log_det + tr_inv)               # (G,)
    return s2_grid[np.argmax(ll)]


def _eig_decompose_unit(Rh_unit):
    """Pre-compute eigendecomposition of Rh_unit for fast ML."""
    eig_vals, U = np.linalg.eigh(Rh_unit)
    eig_vals = np.maximum(eig_vals, 0)
    return eig_vals, U


def _fast_lmmse(Rh, sigma_n2):
    """LMMSE filter matrix via eigendecomposition — for one-time calls only."""
    eig_vals, U = np.linalg.eigh(Rh)
    eig_vals = np.maximum(eig_vals, 0)
    w = eig_vals / (eig_vals + sigma_n2)       # Wiener gains
    return U @ np.diag(w) @ U.conj().T


def _lmmse_matvec(y, eig_vals, U, sigma_n2):
    """Apply LMMSE filter to vector y using PRE-COMPUTED eigenvectors.
    h_est = U diag(λ/(λ+σ_n²)) U^H y  —  O(N²) matvec, NO eigh.
    This is 56× faster than _fast_lmmse for N=80."""
    w = eig_vals / (eig_vals + sigma_n2)
    return U @ (w * (U.conj().T @ y))


# =====================================================================
# Helper: save PDF + PNG
# =====================================================================
def save_fig(fig, name):
    pdf_path = os.path.join(OUTDIR, f'{name}.pdf')
    png_path = os.path.join(OUTDIR, f'{name}.png')
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    pdf_kb = os.path.getsize(pdf_path) / 1024
    png_kb = os.path.getsize(png_path) / 1024
    print(f"  -> Saved {name}.pdf ({pdf_kb:.0f} KB) + .png ({png_kb:.0f} KB)")
    plt.close(fig)


# =====================================================================
# Fig 1:  TWO SUBPLOTS — the saturation story
#   (a) J_{σ²}/(A/λ) vs λ/d: EMCF (3 SNR) + Szegő + one i.i.d. ref
#   (b) η = J_EMCF/J_iid vs λ/d: 3 SNR curves
#
#   Page-width figure (7 in × 2.4 in) for IEEE double-column
# =====================================================================
def fig1_saturation():
    print("\n=== Fig 1: FIM saturation (a)(b) subplots ===")
    snr_dbs = [0, 10, 20]
    colors  = ['#2ca02c', '#1f77b4', '#d62728']
    markers = ['v', 'o', '^']
    labels  = ['0 dB', '10 dB', '20 dB']

    # Use finer density sweep for smoother curves
    d_fine = np.array([0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20,
                       0.175, 0.15, 0.125, 0.10, 0.08, 0.06, 0.05])
    lam_d_fine = 1.0 / d_fine

    all_data = {}
    for idx, snr_db in enumerate(snr_dbs):
        sigma_n2 = SIGMA2 / (10**(snr_db/10))
        J_list, J_szego, J_iid_list, eta_list = [], [], [], []
        for dol in d_fine:
            d = dol * LAM
            N = max(int(round(APERTURE/d)), 2)
            Rh = build_Rh(N, d, MU_DEFAULT, SIGMA2, LAM)

            J = compute_FIM_sigma2(Rh, sigma_n2, SIGMA2)
            J_norm = J / (APERTURE/LAM)
            J_list.append(J_norm)

            J_per_N = szego_integral_sigma2(d, MU_DEFAULT, SIGMA2, sigma_n2, LAM)
            J_szego.append(J_per_N * LAM / d)

            J_iid = compute_FIM_iid(N, SIGMA2, sigma_n2)
            J_iid_norm = J_iid / (APERTURE/LAM)
            J_iid_list.append(J_iid_norm)

            eta_list.append(J_norm / J_iid_norm)

        all_data[snr_db] = (J_list, J_szego, J_iid_list, eta_list)
        print(f"  SNR={snr_db:2d}dB: η range [{eta_list[-1]:.3f}, {eta_list[0]:.3f}]")

    # ----- Create figure -----
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    fig.subplots_adjust(wspace=0.35)

    # ===== (a) FIM saturation =====
    for idx, snr_db in enumerate(snr_dbs):
        J_list, J_szego, J_iid_list, _ = all_data[snr_db]
        # EMCF curves (main story)
        ax_a.plot(lam_d_fine, J_list, f'{markers[idx]}-', color=colors[idx],
                  markerfacecolor='none', markersize=4, linewidth=1.3,
                  label=f'EMCF, {labels[idx]}')
        # Szegő asymptotes
        ax_a.plot(lam_d_fine, J_szego, '--', color=colors[idx],
                  alpha=0.5, linewidth=0.9)

    # Single i.i.d. reference (10 dB) — thin dotted, just for scale
    _, _, J_iid_10, _ = all_data[10]
    ax_a.plot(lam_d_fine, J_iid_10, 's:', color='gray', alpha=0.5,
              markersize=2.5, linewidth=0.8, label='i.i.d. (10 dB)')

    # Legend
    leg_elements = []
    for idx in range(3):
        leg_elements.append(
            Line2D([0],[0], color=colors[idx], marker=markers[idx],
                   markerfacecolor='none', markersize=3.5, linewidth=1.2,
                   label=f'{labels[idx]}'))
    leg_elements.append(
        Line2D([0],[0], color='gray', linestyle=':', markersize=2,
               linewidth=0.8, label='i.i.d. (10 dB)'))
    leg_elements.append(
        Line2D([0],[0], color='gray', linestyle='--',
               linewidth=0.9, alpha=0.5, label=r'Szeg$\ddot{\rm o}$'))

    ax_a.legend(handles=leg_elements, loc='upper left', fontsize=6,
                framealpha=0.9, edgecolor='gray', handlelength=2.0)
    ax_a.set_xlabel(r'Antenna density $\lambda/d$')
    ax_a.set_ylabel(r'$J_{\sigma^2}\,/\,(A/\lambda)$')
    ax_a.set_xlim([2, 20])
    ax_a.set_ylim([0, 2.2])
    ax_a.grid(True, linestyle=':', alpha=0.3)
    ax_a.text(0.03, 0.95, '(a)', transform=ax_a.transAxes, fontsize=11,
              fontweight='bold', va='top')
    # Annotate saturation
    ax_a.annotate('saturation',
                  xy=(17, 1.78), xytext=(12, 0.5),
                  fontsize=7, color='#d62728', style='italic',
                  arrowprops=dict(arrowstyle='->', color='#d62728',
                                  lw=0.8, connectionstyle='arc3,rad=0.2'))

    # ===== (b) Information efficiency η =====
    for idx, snr_db in enumerate(snr_dbs):
        _, _, _, eta_list = all_data[snr_db]
        ax_b.plot(lam_d_fine, eta_list, f'{markers[idx]}-', color=colors[idx],
                  markerfacecolor='none', markersize=4, linewidth=1.3,
                  label=f'{labels[idx]}')

    # η = 0.1 reference (90% loss)
    ax_b.axhline(0.1, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)
    ax_b.text(19.5, 0.115, r'$\eta\!=\!0.1$', fontsize=6.5, color='gray',
              ha='right', va='bottom')

    # Shade the "severe saturation" region
    ax_b.fill_between([2, 20], 0, 0.1, color='red', alpha=0.04)
    ax_b.text(18, 0.04, r'$>90\%$ FI loss', fontsize=6, color='#d62728',
              ha='right', style='italic', alpha=0.7)

    ax_b.legend(loc='upper left', fontsize=6.5, framealpha=0.9,
                edgecolor='gray', title='SNR', title_fontsize=6.5)
    ax_b.set_xlabel(r'Antenna density $\lambda/d$')
    ax_b.set_ylabel(r'Information efficiency $\eta$')
    ax_b.set_xlim([2, 20])
    ax_b.set_ylim([0, 0.75])
    ax_b.grid(True, linestyle=':', alpha=0.3)
    ax_b.text(0.03, 0.95, '(b)', transform=ax_b.transAxes, fontsize=11,
              fontweight='bold', va='top')

    save_fig(fig, 'wcl_fig1_saturation')


# =====================================================================
# Fig 2:  η(d/λ) at 3 SNR × 3 angular configs
# =====================================================================
def fig2_eta_map():
    print("\n=== Fig 2: η map (SNR × angular) ===")

    snr_dbs = [0, 10, 20]
    ls_map  = [':', '-', '--']
    lw_map  = [1.2, 1.8, 1.2]

    configs = [
        {'mu': np.array([0.01, 0.0, 0.01]),
         'label': r'Isotropic ($\kappa\!\approx\!0$)', 'color': '#2ca02c'},
        {'mu': np.array([5.0, 0.0, 10.0]),
         'label': r'Moderate ($\kappa\!=\!11.2$)',     'color': '#1f77b4'},
        {'mu': np.array([8.0, 0.0, 12.0]),
         'label': r'Directional ($\kappa\!=\!14.4$)',  'color': '#d62728'},
    ]

    d_fine = np.linspace(0.05, 0.50, 20)

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    for ci, cfg in enumerate(configs):
        for si, snr_db in enumerate(snr_dbs):
            sigma_n2 = SIGMA2 / (10**(snr_db/10))
            eta_list = []
            for dol in d_fine:
                d = dol * LAM
                N = max(int(round(APERTURE/d)), 2)
                Rh = build_Rh(N, d, cfg['mu'], SIGMA2, LAM)
                J_emcf = compute_FIM_sigma2(Rh, sigma_n2, SIGMA2)
                J_iid  = compute_FIM_iid(N, SIGMA2, sigma_n2)
                eta_list.append(J_emcf / J_iid)
            lbl = cfg['label'] if si == 1 else None
            ax.plot(d_fine, eta_list, color=cfg['color'],
                    linestyle=ls_map[si], linewidth=lw_map[si], label=lbl)
            if si == 1 and ci == 1:
                print(f"  η at d=0.05λ: {eta_list[0]:.4f}, d=0.50λ: {eta_list[-1]:.4f}")

    ax.axhline(0.2, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(0.48, 0.215, r'$\eta=0.2$', fontsize=7, color='gray', ha='right')

    leg1 = ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray',
                     fontsize=7)
    snr_handles = [
        Line2D([0],[0], color='k', linestyle=ls_map[i], linewidth=lw_map[i],
               label=f'SNR = {snr_dbs[i]} dB') for i in range(3)
    ]
    leg2 = ax.legend(handles=snr_handles, loc='center right',
                     framealpha=0.9, edgecolor='gray', fontsize=6.5)
    ax.add_artist(leg1)

    ax.set_xlabel(r'Element spacing $d/\lambda$')
    ax.set_ylabel(r'Information efficiency $\eta$')
    ax.set_xlim([0.05, 0.50])
    ax.set_ylim([0, 1.05])
    ax.grid(True, linestyle=':', alpha=0.4)
    save_fig(fig, 'wcl_fig2_eta_map')


# =====================================================================
# Fig 3:  Ch.Est. NMSE vs T
# =====================================================================
def fig3_pilot_nmse():
    print("\n=== Fig 3: Channel estimation NMSE (Monte Carlo) ===")
    np.random.seed(42)

    snr_db = 10
    sigma_n2 = SIGMA2 / (10**(snr_db/10))
    s2_grid = np.linspace(0.1, 3.0, 80)

    T_values = np.array([1, 2, 3, 5, 8, 12, 20, 32, 48, 64, 80, 100, 128])
    n_mc = 120

    d_A = 0.10 * LAM;  N_A = int(round(APERTURE / d_A))
    Rh_A = build_Rh(N_A, d_A, MU_DEFAULT, SIGMA2, LAM)
    Rh_unit_A = Rh_A / SIGMA2
    r0_A = np.real(Rh_A[0, 0])

    d_B = 0.25 * LAM;  N_B = int(round(APERTURE / d_B))
    Rh_B = build_Rh(N_B, d_B, MU_DEFAULT, SIGMA2, LAM)
    Rh_unit_B = Rh_B / SIGMA2
    r0_B = np.real(Rh_B[0, 0])

    configs = [
        {'label': r'$d\!=\!0.1\lambda$', 'N': N_A, 'Rh': Rh_A,
         'Rh_unit': Rh_unit_A, 'r0': r0_A,
         'c_emcf': '#1f77b4', 'c_samp': '#d62728',
         'mk_e': 'o', 'mk_s': 's', 'ls': '-'},
        {'label': r'$d\!=\!0.25\lambda$', 'N': N_B, 'Rh': Rh_B,
         'Rh_unit': Rh_unit_B, 'r0': r0_B,
         'c_emcf': '#17becf', 'c_samp': '#e377c2',
         'mk_e': 'D', 'mk_s': '^', 'ls': '--'},
    ]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    for cfg in configs:
        N = cfg['N']; Rh = cfg['Rh']; Rh_unit = cfg['Rh_unit']
        # Pre-decompose ONCE per config
        eig_unit, U_unit = _eig_decompose_unit(Rh_unit)
        L_h, L_y = precompute_chol(Rh, sigma_n2)
        W_oracle = _fast_lmmse(Rh, sigma_n2)
        nmse_oracle = np.real(np.trace(Rh - W_oracle @ Rh)) / np.real(np.trace(Rh))

        # Mismatched i.i.d.: scalar Wiener gain
        w_iid = cfg['r0'] / (cfg['r0'] + sigma_n2)

        T_use = T_values[T_values <= max(128, 2*N)]
        n_T = len(T_use)
        nmse_emcf = np.zeros(n_T)
        nmse_samp = np.zeros(n_T)
        nmse_mm   = np.zeros(n_T)

        print(f"  {cfg['label']}: N={N}, oracle NMSE = {10*log10(nmse_oracle):.1f} dB")

        for ti, T in enumerate(T_use):
            mse_e = mse_s = mse_m = power = 0.0
            for mc in range(n_mc):
                Y_train = generate_snapshots_fast(T, L_y, N)
                h_true, y_test = generate_h_and_y_fast(L_h, sigma_n2, N)
                power += np.real(np.vdot(h_true, h_true))

                # EMCF-parametric (fast: reuse U_unit, no eigh)
                s2_hat = ml_estimate_sigma2_emcf(Y_train, eig_unit, U_unit,
                                                  sigma_n2, s2_grid)
                h_est_e = _lmmse_matvec(y_test, s2_hat * eig_unit, U_unit, sigma_n2)
                err = h_est_e - h_true
                mse_e += np.real(np.vdot(err, err))

                # Sample-covariance
                if T >= 2:
                    R_s = (Y_train @ Y_train.conj().T) / T
                    Rh_s = R_s - sigma_n2*np.eye(N)
                    ev, evc = np.linalg.eigh(Rh_s)
                    ev = np.maximum(ev, 0)
                    w_s = ev / (ev + sigma_n2)
                    h_est_s = (evc * w_s) @ (evc.conj().T @ y_test)
                    err_s = h_est_s - h_true
                    mse_s += np.real(np.vdot(err_s, err_s))
                else:
                    mse_s += np.real(np.vdot(h_true, h_true))

                # Mismatched i.i.d.
                err_m = w_iid * y_test - h_true
                mse_m += np.real(np.vdot(err_m, err_m))

            avg_pow = power / n_mc
            nmse_emcf[ti] = (mse_e/n_mc) / avg_pow
            nmse_samp[ti] = (mse_s/n_mc) / avg_pow
            nmse_mm[ti]   = (mse_m/n_mc) / avg_pow

            if T in [1, 5, 20, 80, 128]:
                print(f"    T={T:3d}: EMCF={10*log10(max(nmse_emcf[ti],1e-10)):.1f}, "
                      f"Samp={10*log10(max(nmse_samp[ti],1e-10)):.1f}, "
                      f"Mismatch={10*log10(max(nmse_mm[ti],1e-10)):.1f} dB")

        ax.axhline(nmse_oracle, color=cfg['c_emcf'], linestyle=':', linewidth=0.8,
                   alpha=0.6)

        ax.semilogy(T_use, nmse_emcf, marker=cfg['mk_e'], linestyle=cfg['ls'],
                    color=cfg['c_emcf'], markerfacecolor='none', markersize=4,
                    label=f'EMCF {cfg["label"]}')
        ax.semilogy(T_use, nmse_samp, marker=cfg['mk_s'], linestyle=cfg['ls'],
                    color=cfg['c_samp'], markerfacecolor='none', markersize=4,
                    label=f'Samp-cov {cfg["label"]}')

        if cfg['N'] == N_A:
            ax.semilogy(T_use, nmse_mm, 'x-', color='#7f7f7f', markersize=3,
                        linewidth=1.0,
                        label=r'Mismatch i.i.d. ' + cfg['label'])

        ax.axvline(N, color=cfg['c_samp'], linestyle='--', linewidth=0.6, alpha=0.35)

    ax.annotate('', xy=(2, 0.06), xytext=(80, 0.06),
                arrowprops=dict(arrowstyle='<->', color='#2ca02c', lw=1.5))
    ax.text(12, 0.042, r'$\approx\!80\times$ fewer pilots',
            fontsize=7.5, ha='center', color='#2ca02c', fontweight='bold')

    ax.set_xlabel('Number of pilot snapshots $T$')
    ax.set_ylabel('Channel estimation NMSE')
    ax.set_xscale('log')
    ax.set_xlim([1, 150])
    ax.set_ylim([0.01, 1.5])
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray', fontsize=5.5)
    ax.grid(True, which='both', linestyle=':', alpha=0.3)
    ax.text(0.02, 0.02, rf'SNR$\!=\!{snr_db}$ dB, $A\!=\!8\lambda$',
            transform=ax.transAxes, fontsize=7,
            bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.8),
            verticalalignment='bottom')
    save_fig(fig, 'wcl_fig3_pilot_nmse')


# =====================================================================
# Fig 4:  J_{σ²} + J_{μ_x} vs density, 3 APS
# =====================================================================
def fig4_angular_multi_param():
    print("\n=== Fig 4: J_{σ²} + J_{μ_x} (3 APS) ===")

    snr_db = 10
    sigma_n2 = SIGMA2 / (10**(snr_db/10))

    configs = [
        {'mu': np.array([0.01, 0.0, 0.01]),
         'label': r'Isotropic ($\kappa\!\approx\!0$)',
         'color': '#2ca02c', 'marker': '^'},
        {'mu': np.array([5.0, 0.0, 10.0]),
         'label': r'Moderate ($\kappa\!=\!11.2$)',
         'color': '#1f77b4', 'marker': 'o'},
        {'mu': np.array([8.0, 0.0, 12.0]),
         'label': r'Directional ($\kappa\!=\!14.4$)',
         'color': '#d62728', 'marker': 's'},
    ]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    for cfg in configs:
        J_s2, J_mu = [], []
        for dol in D_OVER_LAM:
            d = dol * LAM
            N = max(int(round(APERTURE/d)), 2)
            Rh = build_Rh(N, d, cfg['mu'], SIGMA2, LAM)
            J_s2.append(compute_FIM_sigma2(Rh, sigma_n2, SIGMA2)
                        / (APERTURE/LAM))
            J_mu.append(compute_FIM_mu_x_numerical(N, d, cfg['mu'],
                        SIGMA2, sigma_n2, LAM) / (APERTURE/LAM))
            print(f"  {cfg['label'][:10]}  d/λ={dol:.2f}: J_s2={J_s2[-1]:.3f}, J_mu={J_mu[-1]:.3f}")

        ax.plot(LAM_OVER_D, J_s2, f"{cfg['marker']}-", color=cfg['color'],
                markerfacecolor='none', markersize=5, label=cfg['label'])
        ax.plot(LAM_OVER_D, J_mu, f"{cfg['marker']}--", color=cfg['color'],
                markerfacecolor='none', markersize=4, alpha=0.7)

    handles_cfg = [Line2D([0],[0], color=c['color'], marker=c['marker'],
                          markerfacecolor='none', label=c['label'])
                   for c in configs]
    handles_param = [
        Line2D([0],[0], color='k', linestyle='-',  label=r'$J_{\sigma^2}$'),
        Line2D([0],[0], color='k', linestyle='--', label=r'$J_{\mu_x}$'),
    ]
    leg1 = ax.legend(handles=handles_cfg, loc='upper left', fontsize=7,
                     framealpha=0.9, edgecolor='gray')
    leg2 = ax.legend(handles=handles_param, loc='lower right', fontsize=7.5,
                     framealpha=0.9, edgecolor='gray')
    ax.add_artist(leg1)

    ax.set_xlabel(r'Antenna density $\lambda/d$')
    ax.set_ylabel(r'$J_{\theta_i}\,/\,(A/\lambda)$')
    ax.set_xlim([2, 20])
    ax.grid(True, linestyle=':', alpha=0.4)
    save_fig(fig, 'wcl_fig4_angular_multi')


# =====================================================================
# Fig 5:  NMSE vs d/λ at fixed T (design chart)
# =====================================================================
def fig5_design_chart():
    print("\n=== Fig 5: NMSE vs d/λ at fixed T (design chart) ===")
    np.random.seed(123)

    snr_db = 10
    sigma_n2 = SIGMA2 / (10**(snr_db/10))
    s2_grid = np.linspace(0.1, 3.0, 80)

    d_sweep = np.array([0.50, 0.40, 0.30, 0.25, 0.20, 0.15,
                         0.12, 0.10, 0.08, 0.06, 0.05])
    n_mc = 100

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    oracle_list = []
    for dol in d_sweep:
        d = dol * LAM
        N = max(int(round(APERTURE/d)), 2)
        Rh = build_Rh(N, d, MU_DEFAULT, SIGMA2, LAM)
        W_g = _fast_lmmse(Rh, sigma_n2)
        oracle_list.append(np.real(np.trace(Rh - W_g @ Rh))
                          / np.real(np.trace(Rh)))
    ax.semilogy(d_sweep, oracle_list, 'k:', linewidth=1.2, label='Oracle LMMSE')

    print("  EMCF T=5 ...")
    nmse_emcf_5 = _mc_sweep_emcf(d_sweep, 5, sigma_n2, s2_grid, n_mc)
    ax.semilogy(d_sweep, nmse_emcf_5, 'o-', color='#1f77b4',
                markerfacecolor='none', markersize=5,
                label=r'EMCF, $T\!=\!5$')

    print("  Samp-cov T=5 ...")
    nmse_samp_5 = _mc_sweep_samp(d_sweep, 5, sigma_n2, n_mc)
    ax.semilogy(d_sweep, nmse_samp_5, 's--', color='#ff7f0e',
                markerfacecolor='none', markersize=4,
                label=r'Samp-cov, $T\!=\!5$')

    print("  Samp-cov T=20 ...")
    nmse_samp_20 = _mc_sweep_samp(d_sweep, 20, sigma_n2, n_mc)
    ax.semilogy(d_sweep, nmse_samp_20, '^--', color='#d62728',
                markerfacecolor='none', markersize=4,
                label=r'Samp-cov, $T\!=\!20$')

    print("  Samp-cov T=N ...")
    nmse_samp_N = []
    for dol in d_sweep:
        d = dol * LAM
        N = max(int(round(APERTURE/d)), 2)
        nmse_samp_N.append(_mc_single_samp(N, d, N, sigma_n2, n_mc))
    ax.semilogy(d_sweep, nmse_samp_N, 'v-', color='#9467bd',
                markerfacecolor='none', markersize=4,
                label=r'Samp-cov, $T\!=\!N$')

    ax.set_xlabel(r'Element spacing $d/\lambda$')
    ax.set_ylabel('Channel estimation NMSE')
    ax.set_xlim([0.05, 0.50])
    ax.set_ylim([0.01, 1.5])
    ax.legend(loc='upper left', framealpha=0.9, edgecolor='gray', fontsize=6.5)
    ax.grid(True, which='both', linestyle=':', alpha=0.3)
    ax.text(0.98, 0.02, rf'SNR$\!=\!{snr_db}$ dB, $A\!=\!8\lambda$',
            transform=ax.transAxes, fontsize=7, ha='right',
            bbox=dict(boxstyle='round', fc='lightyellow', ec='gray', alpha=0.8),
            verticalalignment='bottom')
    save_fig(fig, 'wcl_fig5_design_chart')


# --- MC helpers ---
def _mc_sweep_emcf(d_sweep, T, sigma_n2, s2_grid, n_mc):
    results = []
    for dol in d_sweep:
        d = dol * LAM
        N = max(int(round(APERTURE/d)), 2)
        Rh = build_Rh(N, d, MU_DEFAULT, SIGMA2, LAM)
        Rh_unit = Rh / SIGMA2
        eig_unit, U_unit = _eig_decompose_unit(Rh_unit)
        L_h, L_y = precompute_chol(Rh, sigma_n2)
        mse_sum = power_sum = 0.0
        for mc in range(n_mc):
            Y_train = generate_snapshots_fast(T, L_y, N)
            h_true, y_test = generate_h_and_y_fast(L_h, sigma_n2, N)
            power_sum += np.real(np.vdot(h_true, h_true))
            s2_hat = ml_estimate_sigma2_emcf(Y_train, eig_unit, U_unit,
                                              sigma_n2, s2_grid)
            h_est = _lmmse_matvec(y_test, s2_hat * eig_unit, U_unit, sigma_n2)
            err = h_est - h_true
            mse_sum += np.real(np.vdot(err, err))
        nmse = (mse_sum/n_mc) / (power_sum/n_mc)
        results.append(nmse)
        print(f"    d={dol:.2f}λ N={N}: {10*log10(max(nmse,1e-10)):.1f} dB")
    return results

def _mc_sweep_samp(d_sweep, T, sigma_n2, n_mc):
    results = []
    for dol in d_sweep:
        d = dol * LAM
        N = max(int(round(APERTURE/d)), 2)
        results.append(_mc_single_samp(N, d, T, sigma_n2, n_mc))
        print(f"    d={dol:.2f}λ N={N}: {10*log10(max(results[-1],1e-10)):.1f} dB")
    return results

def _mc_single_samp(N, d, T, sigma_n2, n_mc):
    Rh = build_Rh(N, d, MU_DEFAULT, SIGMA2, LAM)
    L_h, L_y = precompute_chol(Rh, sigma_n2)
    mse_sum = power_sum = 0.0
    for mc in range(n_mc):
        Y_train = generate_snapshots_fast(T, L_y, N)
        h_true, y_test = generate_h_and_y_fast(L_h, sigma_n2, N)
        power_sum += np.real(np.vdot(h_true, h_true))
        if T >= 2:
            R_s = (Y_train @ Y_train.conj().T) / T
            Rh_s = R_s - sigma_n2*np.eye(N)
            ev, evc = np.linalg.eigh(Rh_s)
            ev = np.maximum(ev, 0)
            w_s = ev / (ev + sigma_n2)
            h_est = (evc * w_s) @ (evc.conj().T @ y_test)
            err = h_est - h_true
            mse_sum += np.real(np.vdot(err, err))
        else:
            mse_sum += np.real(np.vdot(h_true, h_true))
    return (mse_sum/n_mc) / (power_sum/n_mc)


# =====================================================================
# Table I verification
# =====================================================================
def print_table_I():
    print("\n=== Table I: Key Numerical Values ===")
    print(f"{'d/λ':>6s} {'N':>4s} {'η(10dB)':>10s} {'J_σ²/N':>10s} {'Oracle NMSE':>12s}")
    print("-" * 50)
    snr_db = 10
    sigma_n2 = SIGMA2 / (10**(snr_db/10))
    for dol in [0.50, 0.25, 0.10, 0.05]:
        d = dol * LAM
        N = max(int(round(APERTURE/d)), 2)
        Rh = build_Rh(N, d, MU_DEFAULT, SIGMA2, LAM)
        J_emcf = compute_FIM_sigma2(Rh, sigma_n2, SIGMA2)
        J_iid  = compute_FIM_iid(N, SIGMA2, sigma_n2)
        eta = J_emcf / J_iid
        W = _fast_lmmse(Rh, sigma_n2)
        nmse = np.real(np.trace(Rh - W @ Rh)) / np.real(np.trace(Rh))
        print(f"{dol:6.2f} {N:4d} {eta:10.4f} {J_emcf/N:10.4f} {10*log10(nmse):12.2f} dB")


# =====================================================================
# RUN ALL
# =====================================================================
if __name__ == '__main__':
    run_figs = None
    if '--fig' in sys.argv:
        idx = sys.argv.index('--fig')
        if idx + 1 < len(sys.argv):
            run_figs = [int(x) for x in sys.argv[idx+1].split(',')]

    print("=" * 60)
    print("EIT-ISAC WCL Figure Generation v6")
    print(f"Output directory: {OUTDIR}")
    print("=" * 60)
    t0 = time.time()

    fig_map = {
        1: ('Fig 1: FIM Saturation (a)(b)', fig1_saturation),
        2: ('Fig 2: η Map',                 fig2_eta_map),
        3: ('Fig 3: Pilot NMSE',            fig3_pilot_nmse),
        4: ('Fig 4: Angular Multi-Param',   fig4_angular_multi_param),
        5: ('Fig 5: Design Chart',           fig5_design_chart),
    }

    if run_figs is None:
        run_figs = [1, 2, 3, 4, 5]

    for fig_num in run_figs:
        if fig_num in fig_map:
            name, func = fig_map[fig_num]
            func()

    print_table_I()

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Completed in {elapsed:.1f}s")
    print(f"Output: {OUTDIR}/")
    print(f"{'='*60}")

    print("\nGenerated files:")
    for f in sorted(os.listdir(OUTDIR)):
        fpath = os.path.join(OUTDIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {f:40s} {size_kb:8.1f} KB")