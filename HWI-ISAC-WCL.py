"""
================================================================================
  WCL v3 — Physics-Based vs. kappa Model: Bidirectional HWI Asymmetry in ISAC
================================================================================
  Authors : Haofan Dong, Houtianfu Wang, Hanlin Cai, Ozgur B. Akan
  Venue   : IEEE Wireless Communications Letters (WCL), 2026
  Version : v3.4 (Mar 3, 2026) -- local-runnable edition

  Figures produced (all saved to figs/):
    Fig 2 (double-col): PA overestimation ratio + Gap vs IBO
    Fig 3 (single-col): PN velocity degradation vs SNR
    Fig 4 (single-col): Joint IBO-beta design map
    Fig 5 (double-col): Pareto frontier + Bidirectional asymmetry bar chart
    Fig 6 (double-col): Joint PA+PN verification + DPD sensitivity  ← NEW

  Run: Colab / Python 3.8+ / NumPy + Matplotlib
  Time: ~4 min (MC), fast test: N_MC_PA=500, N_MC_PN=300
================================================================================
"""

import numpy as np
from numpy.linalg import inv
from numpy.fft import fft, ifft
import matplotlib
matplotlib.use("Agg")  # headless for local batch run
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import os, time

os.makedirs('figs', exist_ok=True)

# ==============================================================================
# 0. IEEE formatting + colour palette
# ==============================================================================
rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10,
    'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
    'lines.linewidth': 1.3, 'lines.markersize': 5,
    'figure.dpi': 150, 'savefig.dpi': 600,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'axes.linewidth': 0.6, 'grid.linewidth': 0.4, 'grid.alpha': 0.3,
    'legend.framealpha': 0.9, 'legend.edgecolor': '0.8',
})

CB = '#4477AA'; CC = '#66CCEE'; CG = '#228833'
CY = '#CCBB44'; CR = '#EE6677'; CP = '#AA3377'
COL1 = 3.5; COL2 = 7.16

# ==============================================================================
# 1. System parameters (3GPP NR FR2)
# ==============================================================================
N = 256; M = 14; delta_f = 120e3
T_cp = 0.59e-6; T_sym = 1/delta_f + T_cp
fc = 28e9; c = 3e8; lam = c/fc
alpha_s = 1e-4 * np.exp(1j*0.3); N_p = 16

np.random.seed(42)
cst = np.array([-3,-1,1,3]) / np.sqrt(10)
X = np.random.choice(cst,(N,M)) + 1j*np.random.choice(cst,(N,M))
P_X = np.mean(np.abs(X)**2)

k_c = np.arange(N) - (N-1)/2
m_c = np.arange(M) - (M-1)/2
E20_X = sum(k_c[k]**2 * np.sum(np.abs(X[k,:])**2) for k in range(N))
E0_X  = np.sum(np.abs(X)**2)
m_norm2 = np.sum(m_c**2)
E_per = E0_X / M

print("=" * 60)
print("WCL v3.3 — Physics-Based vs. kappa Model")
print("=" * 60)
print(f"N={N}, M={M}, Df={delta_f/1e3:.0f} kHz, fc={fc/1e9:.0f} GHz, NM={N*M}")

# ==============================================================================
# 2. Core functions
# ==============================================================================
def rapp_pa(x, A_sat, p=3):
    r = np.abs(x)
    return r/(1+(r/A_sat)**(2*p))**(1/(2*p)) * np.exp(1j*np.angle(x))

def get_pa_output(X, IBO_dB, p=3):
    N_ = X.shape[0]
    P_td = np.mean(np.abs(ifft(X[:,0])*np.sqrt(N_))**2)
    A_sat = np.sqrt(P_td * 10**(IBO_dB/10))
    Z = np.zeros_like(X)
    for m in range(X.shape[1]):
        x_t = ifft(X[:,m]) * np.sqrt(N_)
        Z[:,m] = fft(rapp_pa(x_t, A_sat, p)) / np.sqrt(N_)
    return Z

def bussgang_params(Xf, Zf):
    aB = np.mean(Zf*np.conj(Xf)) / np.mean(np.abs(Xf)**2)
    return aB, np.mean(np.abs(Zf - aB*Xf)**2)

def wiener_cov(M, sd2):
    idx = np.arange(M)
    return sd2 * (np.minimum(idx[:,None], idx[None,:]) + 1)

# ==============================================================================
# 3. Monte Carlo
# ==============================================================================
N_MC_PA = 1500   # fast test: 500
N_MC_PN = 800    # fast test: 300

def mc_pa_range(X, IBO_dB, snr_list, N_mc, tau0=1e-7):
    N_, M_ = X.shape; Z = get_pa_output(X, IBO_dB)
    k_idx = np.arange(N_) - (N_-1)/2
    tau_c = tau0 + np.linspace(-5e-9, 5e-9, 5001)
    S_c = np.exp(1j*2*np.pi*k_idx[:,None]*delta_f*tau_c[None,:])
    out = []
    for snr_dB in snr_list:
        sig = np.sqrt(np.abs(alpha_s)**2*P_X/10**(snr_dB/10))
        mse = 0.0
        for _ in range(N_mc):
            w = (sig/np.sqrt(2))*(np.random.randn(N_,M_)+1j*np.random.randn(N_,M_))
            y = alpha_s*np.exp(-1j*2*np.pi*k_idx[:,None]*delta_f*tau0)*Z + w
            tpl = y*np.conj(Z); met = np.sum(np.abs(S_c.T@tpl)**2, axis=1)
            i0 = np.argmax(met); tc = tau_c[i0]
            tf = tc + np.linspace(-1e-10, 1e-10, 201)
            Sf = np.exp(1j*2*np.pi*k_idx[:,None]*delta_f*tf[None,:])
            mf = np.sum(np.abs(Sf.T@tpl)**2, axis=1); i1 = np.argmax(mf)
            if 0 < i1 < len(tf)-1:
                a,b,cc_ = mf[i1-1],mf[i1],mf[i1+1]; d=a-2*b+cc_
                th = tf[i1] + (0.5*(a-cc_)/d if d!=0 else 0)*(tf[1]-tf[0])
            else: th = tf[i1]
            mse += (th-tau0)**2
        out.append(np.sqrt(mse/N_mc))
        print(f"  PA MC: SNR={snr_dB:2d} dB -> RMSE={out[-1]*c/2:.4e} m")
    return np.array(out)

def mc_pn_doppler(X, beta, snr_list, N_mc, nu0=500.0):
    N_, M_ = X.shape; m_idx = np.arange(M_)-(M_-1)/2
    nu_g = nu0+np.linspace(-500,500,10001)
    D_g = np.exp(-1j*2*np.pi*nu_g[:,None]*m_idx[None,:]*T_sym)
    d0 = np.exp(1j*2*np.pi*nu0*m_idx*T_sym)
    sd_pn = np.sqrt(4*np.pi*beta*T_sym); out = []
    for snr_dB in snr_list:
        sig = np.sqrt(np.abs(alpha_s)**2*P_X/10**(snr_dB/10)); mse = 0.0
        for _ in range(N_mc):
            pn = np.exp(1j*np.cumsum(sd_pn*np.random.randn(M_)))
            w = (sig/np.sqrt(2))*(np.random.randn(N_,M_)+1j*np.random.randn(N_,M_))
            y = alpha_s*pn[None,:]*d0[None,:]*X + w
            r = np.sum(y*np.conj(X), axis=0); met = np.abs(D_g@r)**2
            i0 = np.argmax(met)
            if 0<i0<len(nu_g)-1:
                a,b,cc_=met[i0-1],met[i0],met[i0+1]; d=a-2*b+cc_
                nh=nu_g[i0]+(0.5*(a-cc_)/d if d!=0 else 0)*(nu_g[1]-nu_g[0])
            else: nh=nu_g[i0]
            mse+=((nh-nu0)*c/(2*fc))**2
        out.append(np.sqrt(mse/N_mc))
        print(f"  PN MC: SNR={snr_dB:2d} dB -> vel RMSE={out[-1]:.4f} m/s")
    return np.array(out)

print("\n" + "="*60 + "\nMonte Carlo\n" + "="*60)
t0 = time.time()
mc_snr = np.array([-10, -5, 0, 5, 10, 15, 20, 25, 30])

print(f"\n--- PA (IBO=5 dB, N_MC={N_MC_PA}) ---")
pa_mc_tau = mc_pa_range(X, 5, mc_snr, N_MC_PA)

print(f"\n--- PN (beta=100 Hz, N_MC={N_MC_PN}) ---")
pn_mc_vel = mc_pn_doppler(X, 100, mc_snr, N_MC_PN)

print(f"\nMC done in {time.time()-t0:.1f} s")

# ==============================================================================
# 4. CRB closed-form computation
# ==============================================================================
print("\n" + "="*60 + "\nCRB Computation\n" + "="*60)

snr_r = np.arange(0, 35, 0.5)
snr_pn = np.arange(-20, 45, 0.5)
ibo_list = [3, 5, 7]
beta_list = [50, 100, 500, 1000]

# 4a. PA ratio + gap
pa_ratio, pa_abs = {}, {}
for IBO in ibo_list:
    Z = get_pa_output(X, IBO)
    aB, sd2 = bussgang_params(X.ravel(), Z.ravel())
    E20_Z = sum(k_c[k]**2*np.sum(np.abs(Z[k,:])**2) for k in range(N))
    ratios, true_r = [], []
    for snr in snr_r:
        s2 = np.abs(alpha_s)**2*P_X/10**(snr/10)
        se2 = np.abs(alpha_s)**2*sd2 + s2
        ct = s2/(2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20_Z)
        ck = se2/(2*np.abs(alpha_s)**2*np.abs(aB)**2*(2*np.pi*delta_f)**2*E20_X)
        ratios.append(ck/ct); true_r.append(np.sqrt(ct)*c/2)
    pa_ratio[IBO] = np.array(ratios)
    pa_abs[IBO] = dict(true=np.array(true_r), aB=aB, sd2=sd2, E20_Z=E20_Z)

mc_ratio_pa = np.array([pa_mc_tau[i]**2 /
    (np.abs(alpha_s)**2*P_X/10**(snr/10) /
     (2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*pa_abs[5]['E20_Z']))
    for i, snr in enumerate(mc_snr)])

ibo_sweep = np.arange(2, 15, 0.5)
pa_gap = {}
for snr_dB in [10, 20, 30]:
    gaps = []
    for IBO in ibo_sweep:
        Z_ = get_pa_output(X, IBO)
        aB_, sd2_ = bussgang_params(X.ravel(), Z_.ravel())
        E20_ = sum(k_c[k]**2*np.sum(np.abs(Z_[k,:])**2) for k in range(N))
        s2 = np.abs(alpha_s)**2*P_X/10**(snr_dB/10)
        se2 = np.abs(alpha_s)**2*sd2_ + s2
        ct = s2/(2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20_)
        ck = se2/(2*np.abs(alpha_s)**2*np.abs(aB_)**2*(2*np.pi*delta_f)**2*E20_X)
        gaps.append(10*np.log10(ck/ct))
    pa_gap[snr_dB] = np.array(gaps)

# 4b. PN velocity CRB
pn_data = {}
for beta in beta_list:
    sd2_pn = 4*np.pi*beta*T_sym; C = wiener_cov(M, sd2_pn)
    crb_vel, crb_id = [], []
    for snr in snr_pn:
        s2 = np.abs(alpha_s)**2*P_X/10**(snr/10)
        g0 = 2*np.abs(alpha_s)**2*E_per/s2
        J = g0*(2*np.pi*T_sym)**2*(m_c@inv(g0*C+np.eye(M))@m_c)
        crb_vel.append(np.sqrt(1/max(J,1e-30))*c/(2*fc))
        J_id = g0*(2*np.pi*T_sym)**2*m_norm2
        crb_id.append(np.sqrt(1/max(J_id,1e-30))*c/(2*fc))
    fv = 1/((2*np.pi*T_sym)**2*m_c@inv(C)@m_c)
    pn_data[beta] = dict(crb_vel=np.array(crb_vel), crb_id=np.array(crb_id),
                         floor=np.sqrt(fv)*c/(2*fc))

# 4c. IBO-beta design grid (for Fig 4)
snr_d = 20
ibo_grid = np.arange(2, 12.1, 0.2)
beta_grid = np.logspace(np.log10(10), np.log10(2000), 80)
IBO_M, BETA_M = np.meshgrid(ibo_grid, beta_grid)
vel_crb = np.zeros_like(IBO_M)
comm_rate = np.zeros_like(IBO_M)

for j, IBO in enumerate(ibo_grid):
    Z_ = get_pa_output(X, IBO)
    aB_, sd2_ = bussgang_params(X.ravel(), Z_.ravel())
    E_Z = np.sum(np.abs(Z_)**2)/M
    gcp = 10**(snr_d/10); sth2 = 1/(2*N_p*gcp)
    sinr = np.abs(aB_)**2*gcp/(sd2_*gcp/P_X + np.abs(aB_)**2*gcp*sth2 + 1)
    rate = (N-N_p)/N*np.log2(1+sinr)
    for i, beta in enumerate(beta_grid):
        sd2_pn = 4*np.pi*beta*T_sym; C = wiener_cov(M, sd2_pn)
        s2s = np.abs(alpha_s)**2*P_X/10**(snr_d/10)
        g0 = 2*np.abs(alpha_s)**2*E_Z/s2s
        J = g0*(2*np.pi*T_sym)**2*(m_c@inv(g0*C+np.eye(M))@m_c)
        vel_crb[i,j] = np.sqrt(1/max(J,1e-30))*c/(2*fc)
        comm_rate[i,j] = rate

# ---------- NEW: 4d. Joint PA+PN verification (Fig 6a) ----------
print("\n--- Joint PA+PN verification (Fig 6a) ---")
snr_jv = 20                           # fixed SNR
beta_jv = [50, 100, 500]              # 3 curves
ibo_jv = np.arange(2, 10.1, 0.25)     # IBO sweep

joint_vel = {}   # beta -> array of velocity CRB over IBO
for beta in beta_jv:
    sd2_pn = 4*np.pi*beta*T_sym; C = wiener_cov(M, sd2_pn)
    crbs = []
    for IBO in ibo_jv:
        Z_ = get_pa_output(X, IBO)
        E_Z = np.sum(np.abs(Z_)**2)/M
        s2s = np.abs(alpha_s)**2*P_X/10**(snr_jv/10)
        g0 = 2*np.abs(alpha_s)**2*E_Z/s2s
        J = g0*(2*np.pi*T_sym)**2*(m_c@inv(g0*C+np.eye(M))@m_c)
        crbs.append(np.sqrt(1/max(J,1e-30))*c/(2*fc))
    joint_vel[beta] = np.array(crbs)
    dv = np.max(crbs) - np.min(crbs)
    print(f"  beta={beta:3d} Hz: vel range [{np.min(crbs):.4f}, "
          f"{np.max(crbs):.4f}] m/s, Delta={dv:.5f} m/s")

# ---------- NEW: 4e. DPD template error sensitivity (Fig 6b) ----------
print("\n--- DPD template error sensitivity (Fig 6b) ---")
IBO_dpd = 5; snr_dpd = 20
Z_ref = get_pa_output(X, IBO_dpd)
E20_Zref = sum(k_c[k]**2*np.sum(np.abs(Z_ref[k,:])**2) for k in range(N))
P_Zref = np.mean(np.abs(Z_ref)**2)
s2_dpd = np.abs(alpha_s)**2*P_X/10**(snr_dpd/10)

# True CRB (no template error)
crb_true_range = s2_dpd / (2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20_Zref)
print(f"  True range CRB: {np.sqrt(crb_true_range)*c/2:.4e} m")

error_dB = np.arange(-40, -5, 0.5)    # template error NMSE (dB)
np.random.seed(123)
N_trial = 50                           # average over random error realisations
overhead_dB_arr = []

for edB in error_dB:
    e_pow = P_Zref * 10**(edB/10)      # error power per element
    overhead_trials = []
    for _ in range(N_trial):
        # Random template error in frequency domain
        E = np.sqrt(e_pow/2)*(np.random.randn(N,M)+1j*np.random.randn(N,M))
        Z_hat = Z_ref + E               # mismatched template
        # E20 with mismatched template
        E20_Zhat = sum(k_c[k]**2*np.sum(np.abs(Z_hat[k,:])**2) for k in range(N))
        # Effective noise: original noise + mismatch contribution
        # Mismatch residual: alpha_s * (Z - Z_hat) = -alpha_s * E
        # |alpha_s|^2 * E[|E|^2] per element * NM total elements -> already in E20
        # CRB with mismatched template (MLE uses Z_hat as reference):
        #   sigma_eff^2 = sigma^2 + |alpha_s|^2 * sigma_E^2
        #   E20_eff uses Z_hat (which has slightly different spectral content)
        se2_eff = s2_dpd + np.abs(alpha_s)**2 * e_pow
        crb_mis = se2_eff / (2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20_Zhat)
        overhead_trials.append(10*np.log10(crb_mis / crb_true_range))
    overhead_dB_arr.append(np.mean(overhead_trials))

overhead_dB_arr = np.array(overhead_dB_arr)
print(f"  Error=-30 dB: overhead={overhead_dB_arr[np.argmin(np.abs(error_dB+30))]:.2f} dB")
print(f"  Error=-20 dB: overhead={overhead_dB_arr[np.argmin(np.abs(error_dB+20))]:.2f} dB")
print(f"  Error=-10 dB: overhead={overhead_dB_arr[np.argmin(np.abs(error_dB+10))]:.2f} dB")

print("\nCRB + joint verification done.")

# ==============================================================================
# 5. FIGURE 2 — PA Overestimation + Gap vs IBO (double-col)
# ==============================================================================
print("\nFig 2: PA analysis...")
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(COL2, 2.6))

ic = {3: CR, 5: CG, 7: CB}; im_ = {3: 'o', 5: 's', 7: '^'}
for IBO in ibo_list:
    ax2a.plot(snr_r, 10*np.log10(pa_ratio[IBO]), color=ic[IBO],
              marker=im_[IBO], markevery=10, ms=4.5, label=f'IBO = {IBO} dB')
ax2a.plot(mc_snr, 10*np.log10(mc_ratio_pa), 'o', color=CG, mfc='none',
          mew=1.5, ms=7, zorder=10, label='MC/CRB$_{\\mathrm{true}}$ (IBO=5)')
ax2a.axhline(0, color='k', ls=':', lw=0.7)
ax2a.axhline(3, color='0.5', ls='-.', lw=0.6)
ax2a.text(0.5, 3.4, '3 dB', fontsize=6.5, color='0.4')
ax2a.axhspan(3, 15, color=CR, alpha=0.04)
ax2a.set(xlabel='Sensing SNR (dB)', ylabel='$\\kappa$ Overestimation (dB)',
         xlim=[0,30], ylim=[-1.5,14])
ax2a.set_title('(a)', loc='left', fontweight='bold', fontsize=9)
ax2a.legend(loc='upper left', fontsize=6.5); ax2a.grid(True)

spc = {10: CB, 20: CG, 30: CR}; spm = {10: 'o', 20: 's', 30: '^'}
for snr_dB in [10, 20, 30]:
    ax2b.plot(ibo_sweep, pa_gap[snr_dB], color=spc[snr_dB],
              marker=spm[snr_dB], markevery=4, ms=4.5, label=f'SNR = {snr_dB} dB')
ax2b.axhspan(3, 20, color=CR, alpha=0.04)
ax2b.axhline(3, color='0.5', ls='-.', lw=0.6)
ax2b.text(13.2, 3.4, '3 dB', fontsize=6.5, color='0.4')
ax2b.axhline(0, color='k', ls=':', lw=0.7)
ax2b.set(xlabel='Input Back-Off (dB)', ylabel='$\\kappa$ Overestimation (dB)',
         xlim=[2,14], ylim=[-0.5,14])
ax2b.set_title('(b)', loc='left', fontweight='bold', fontsize=9)
ax2b.legend(loc='upper right', fontsize=7); ax2b.grid(True)

plt.tight_layout(w_pad=2.5)
plt.savefig('figs/fig2_pa_analysis.pdf'); plt.savefig('figs/fig2_pa_analysis.png', dpi=600)
plt.close(); print("  Fig 2 done")

# ==============================================================================
# ==============================================================================
# 6. FIGURE 3 — PN Velocity CRB (L-curve) + DPD Sensitivity (double-col)
# ==============================================================================
print("Fig 3: PN L-curve + DPD sensitivity...")
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(COL2, 2.8))

bc = {50: CB, 100: CR, 500: CG, 1000: CP}
bm = {50: 'o', 100: 's', 500: '^', 1000: 'D'}

# (a) Absolute velocity CRB vs SNR — L-curve showing floor saturation
snr_plot_a = np.arange(-20, 45, 0.5)
ideal_vel = []
for snr in snr_plot_a:
    s2 = np.abs(alpha_s)**2*P_X/10**(snr/10)
    g0 = 2*np.abs(alpha_s)**2*E_per/s2
    J_id = g0*(2*np.pi*T_sym)**2*m_norm2
    ideal_vel.append(np.sqrt(1/max(J_id,1e-30))*c/(2*fc))
ideal_vel = np.array(ideal_vel)

pn_vel_abs = {}
for beta in beta_list:
    sd2_pn = 4*np.pi*beta*T_sym; C = wiener_cov(M, sd2_pn)
    crbs = []
    for snr in snr_plot_a:
        s2 = np.abs(alpha_s)**2*P_X/10**(snr/10)
        g0 = 2*np.abs(alpha_s)**2*E_per/s2
        J = g0*(2*np.pi*T_sym)**2*(m_c@inv(g0*C+np.eye(M))@m_c)
        crbs.append(np.sqrt(1/max(J,1e-30))*c/(2*fc))
    pn_vel_abs[beta] = np.array(crbs)

ax3a.semilogy(snr_plot_a, ideal_vel, 'k--', lw=1.0, label='Ideal (no PN)', zorder=1)
for beta in beta_list:
    ax3a.semilogy(snr_plot_a, pn_vel_abs[beta], color=bc[beta],
                  marker=bm[beta], markevery=15, ms=4.5,
                  label=f'$\\beta$ = {beta} Hz')

# MC markers (beta=100)
ax3a.plot(mc_snr, pn_mc_vel, 'o', color=CR, mfc='none', mew=1.5, ms=7,
          zorder=10, label='MC ($\\beta$=100)')

# Automotive threshold
ax3a.axhline(0.5, color='0.4', ls='-.', lw=0.8)
ax3a.text(-18, 0.38, '0.5 m/s (automotive)', fontsize=5.5, color='0.4')

# Floor labels on right edge
for beta in beta_list:
    floor = pn_vel_abs[beta][-1]
    ax3a.text(43.5, floor, f'{floor:.1f}', fontsize=6, color=bc[beta],
              va='center', ha='left', fontweight='bold')

# Gap annotation at SNR=30
snr_ann = 30
idx_ann = np.argmin(np.abs(snr_plot_a - snr_ann))
y_id = ideal_vel[idx_ann]; y_pn = pn_vel_abs[100][idx_ann]
ax3a.annotate('', xy=(snr_ann+1, y_id), xytext=(snr_ann+1, y_pn),
              arrowprops=dict(arrowstyle='<->', color=CR, lw=1.0))
ax3a.text(snr_ann+2.5, np.sqrt(y_id*y_pn),
          f'{10*np.log10(y_pn**2/y_id**2):.0f} dB',
          fontsize=6, color=CR, va='center', ha='left', fontweight='bold')

ax3a.set(xlabel='Sensing SNR (dB)', ylabel='Velocity CRB (m/s)',
         xlim=[-20, 42], ylim=[0.005, 500])
ax3a.set_title('(a)', loc='left', fontweight='bold', fontsize=9)
ax3a.legend(loc='upper right', fontsize=6, handlelength=2)
ax3a.grid(True, which='major', alpha=0.3)
ax3a.grid(True, which='minor', alpha=0.1)

# (b) DPD template error sensitivity
ax3b.plot(error_dB, overhead_dB_arr, color=CB, lw=1.5)

ax3b.axhspan(-0.5, 1, color=CG, alpha=0.08)
ax3b.axhspan(1, 3, color=CY, alpha=0.08)
ax3b.axhspan(3, 20, color=CR, alpha=0.08)

ax3b.axhline(1, color='0.5', ls='-.', lw=0.6)
ax3b.axhline(3, color='0.5', ls='-.', lw=0.6)
ax3b.text(-39.5, 0.4, 'Safe ($<$1 dB)', fontsize=6, color=CG)
ax3b.text(-39.5, 1.8, 'Marginal', fontsize=6, color=CY)
ax3b.text(-39.5, 4.0, 'Degraded', fontsize=6, color=CR)

typical_dpd = -25
idx_typ = np.argmin(np.abs(error_dB - typical_dpd))
ax3b.plot(typical_dpd, overhead_dB_arr[idx_typ], '*', color=CR,
          ms=10, mew=0.5, zorder=10)
ax3b.annotate('Typical DPD\n($-$25 dB)', xy=(typical_dpd, overhead_dB_arr[idx_typ]),
              xytext=(-18, overhead_dB_arr[idx_typ]+2.5), fontsize=6.5,
              ha='center', fontweight='bold', color='0.2',
              arrowprops=dict(arrowstyle='->', lw=0.7, color='0.3'))

ax3b.set(xlabel='Template Error NMSE (dB)',
         ylabel='Range CRB Overhead (dB)',
         xlim=[-40, -6], ylim=[-0.5, 10])
ax3b.grid(True)
ax3b.set_title('(b)', loc='left', fontweight='bold', fontsize=9)
ax3b.text(0.97, 0.03, f'IBO = {IBO_dpd} dB, SNR = {snr_dpd} dB',
          transform=ax3b.transAxes, fontsize=6, ha='right', va='bottom', color='0.4',
          bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.7', alpha=0.85))

plt.tight_layout(w_pad=2.0)
plt.savefig('figs/fig3_pn_analysis.pdf'); plt.savefig('figs/fig3_pn_analysis.png', dpi=600)
plt.close(); print("  Fig 3 done")


# 7. FIGURE 4 — Joint IBO-beta Design Map (single-col)
# ==============================================================================
print("Fig 4: Design map...")
fig4, ax4 = plt.subplots(1, 1, figsize=(COL1, 2.8))

im = ax4.pcolormesh(IBO_M, BETA_M, vel_crb, cmap='YlOrRd',
                     norm=LogNorm(vmin=0.3, vmax=8), shading='gouraud',
                     rasterized=True)
cbar = fig4.colorbar(im, ax=ax4, pad=0.02, aspect=20, shrink=0.95)
cbar.set_label('Vel. CRB (m/s)', fontsize=8)
cbar.ax.tick_params(labelsize=7)

cs_v = ax4.contour(IBO_M, BETA_M, vel_crb, levels=[0.5, 1.0, 2.0, 4.0],
                    colors='white', linewidths=1.2)
ax4.clabel(cs_v, fmt={0.5: '0.5', 1.0: '1', 2.0: '2', 4.0: '4 m/s'},
           fontsize=6, inline_spacing=3)

cs_r = ax4.contour(IBO_M, BETA_M, comm_rate, levels=[4.5, 5.0, 5.5, 6.0],
                    colors=[CB], linewidths=1.0, linestyles='--')
ax4.clabel(cs_r, fmt={4.5: '4.5', 5.0: '5', 5.5: '5.5', 6.0: '6 b/s/Hz'},
           fontsize=6, inline_spacing=3)

ax4.plot(5, 100, '*', color='white', ms=9, mew=0.6, mec='k', zorder=10)
ax4.annotate('Typical', xy=(5, 100), xytext=(7.5, 55), fontsize=6.5,
             ha='center', color='0.15', fontweight='bold',
             arrowprops=dict(arrowstyle='->', lw=0.7, color='0.3'))

ax4.set_yscale('log')
ax4.set(xlabel='Input Back-Off (dB)', ylabel='PN Linewidth $\\beta$ (Hz)',
        xlim=[2, 12], ylim=[10, 2000])

ax4.text(0.97, 0.03, f'SNR = {snr_d} dB', transform=ax4.transAxes,
         fontsize=6.5, ha='right', va='bottom', color='0.4',
         bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.7', alpha=0.85))

plt.tight_layout()
plt.savefig('figs/fig4_design_map.pdf'); plt.savefig('figs/fig4_design_map.png', dpi=600)
plt.close(); print("  Fig 4 done")

# ==============================================================================
# 8. FIGURE 5 — Pareto Frontier + Bidirectional Asymmetry (double-col)
# ==============================================================================
print("Fig 5: Pareto + Asymmetry...")
fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(COL2, 2.8))

# (a) Multi-SNR Pareto frontiers
ibo_sw = np.arange(1, 20, 0.25)
snr_pareto = [10, 20, 30]
snr_pc = {10: CB, 20: CG, 30: CR}
snr_pm = {10: 'o', 20: 's', 30: '^'}

for snr_p in snr_pareto:
    s2sp = np.abs(alpha_s)**2*P_X/10**(snr_p/10)
    gcp = 10**(snr_p/10); sth2 = 1/(2*N_p*gcp)
    ts_, ks_, tr_ = [], [], []
    for IBO in ibo_sw:
        Z_ = get_pa_output(X, IBO)
        aB_, sd2_ = bussgang_params(X.ravel(), Z_.ravel())
        E20_ = sum(k_c[k]**2*np.sum(np.abs(Z_[k,:])**2) for k in range(N))
        ci = s2sp/(2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20_X)
        ct = s2sp/(2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20_)
        se2 = np.abs(alpha_s)**2*sd2_ + s2sp
        ck = se2/(2*np.abs(alpha_s)**2*np.abs(aB_)**2*(2*np.pi*delta_f)**2*E20_X)
        ts_.append(10*np.log10(ct/ci)); ks_.append(10*np.log10(ck/ci))
        sinr = np.abs(aB_)**2*gcp/(sd2_*gcp/P_X + np.abs(aB_)**2*gcp*sth2 + 1)
        tr_.append((N-N_p)/N*np.log2(1+sinr))
    ts_ = np.array(ts_); ks_ = np.array(ks_); tr_ = np.array(tr_)
    col = snr_pc[snr_p]; mk = snr_pm[snr_p]
    ax5a.plot(tr_, ts_, color=col, marker=mk, markevery=12, ms=4.5,
              label=f'True ({snr_p} dB)')
    ax5a.plot(tr_, ks_, color=col, ls='--', marker=mk, markevery=12,
              mfc='none', ms=4.5, label=f'$\\kappa$ ({snr_p} dB)')

ax5a.set(xlabel='Comm. Rate (bits/s/Hz)', ylabel='Range CRB Degradation (dB)')
ax5a.set_title('(a)', loc='left', fontweight='bold', fontsize=9)
from matplotlib.lines import Line2D
leg_el = [
    Line2D([0],[0], color='0.3', lw=1.3, label='True (physics)'),
    Line2D([0],[0], color='0.3', ls='--', lw=1.3, label='$\\kappa$/Bussgang'),
    Line2D([0],[0], color=CB, marker='o', lw=0, ms=5, label='SNR = 10 dB'),
    Line2D([0],[0], color=CG, marker='s', lw=0, ms=5, label='SNR = 20 dB'),
    Line2D([0],[0], color=CR, marker='^', lw=0, ms=5, label='SNR = 30 dB'),
]
ax5a.legend(handles=leg_el, loc='lower left', fontsize=5.5, handlelength=2)
ax5a.grid(True); ax5a.invert_yaxis()

# (b) Bidirectional asymmetry bar chart
IBO_a=5; beta_a=100
Z_a=get_pa_output(X, IBO_a)
aB_a, sd2_a = bussgang_params(X.ravel(), Z_a.ravel())
E20_Za = sum(k_c[k]**2*np.sum(np.abs(Z_a[k,:])**2) for k in range(N))
E_Za = np.sum(np.abs(Z_a)**2)/M
sd2_pna = 4*np.pi*beta_a*T_sym; Ca = wiener_cov(M, sd2_pna)

snr_plot = [10, 20, 30]; xp = np.arange(3); w_ = 0.18
ps, pc, ns, nc = [], [], [], []
for snr in snr_plot:
    s2s = np.abs(alpha_s)**2*P_X/10**(snr/10); sc2 = P_X/10**(snr/10)
    ps.append(10*np.log10(E20_X/E20_Za))
    pc.append(10*np.log10(1/np.abs(aB_a)**2) + 10*np.log10(1+sd2_a/sc2))
    g0 = 2*np.abs(alpha_s)**2*E_Za/s2s
    ns.append(10*np.log10(m_norm2/(m_c@inv(g0*Ca+np.eye(M))@m_c)))
    nc.append(10*np.log10(1+1/(2*N_p)))

ax5b.bar(xp-1.5*w_, ps, w_, color=CB, ec='0.3', lw=0.5, label='PA$\\to$Sens')
ax5b.bar(xp-0.5*w_, pc, w_, color=CC, ec='0.3', lw=0.5, hatch='//', label='PA$\\to$Comm')
ax5b.bar(xp+0.5*w_, ns, w_, color=CR, ec='0.3', lw=0.5, label='PN$\\to$Sens')
ax5b.bar(xp+1.5*w_, nc, w_, color='#FFBBBB', ec='0.3', lw=0.5, hatch='//',
         label='PN$\\to$Comm')
for i in range(3):
    ax5b.annotate(f'{ns[i]/nc[i]:.0f}$\\times$', xy=(xp[i]+0.5*w_, ns[i]),
                  xytext=(0,6), textcoords='offset points',
                  fontsize=7, fontweight='bold', color=CR, ha='center')
ax5b.set(xlabel='SNR (dB)', ylabel='Degradation (dB)')
ax5b.set_xticks(xp); ax5b.set_xticklabels([str(s) for s in snr_plot])
ax5b.legend(loc='upper left', fontsize=6, ncol=2, columnspacing=0.8)
ax5b.grid(True, axis='y')
ax5b.set_title('(b)', loc='left', fontweight='bold', fontsize=9)

plt.tight_layout(w_pad=2.5)
plt.savefig('figs/fig5_pareto_asymmetry.pdf'); plt.savefig('figs/fig5_pareto_asymmetry.png', dpi=600)
plt.close(); print("  Fig 5 done")

# ==============================================================================

# 10. Numerical verification
# ==============================================================================
print("\n" + "="*60 + "\nNumerical Verification\n" + "="*60)

Z_v=get_pa_output(X,5); aB_v,sd2v=bussgang_params(X.ravel(),Z_v.ravel())
E20Zv=sum(k_c[k]**2*np.sum(np.abs(Z_v[k,:])**2) for k in range(N))
EZv=np.sum(np.abs(Z_v)**2)/M

print(f"\nPA (IBO=5): |aB|^2={np.abs(aB_v)**2:.4f}, sd2={sd2v:.6f}")
print(f"  Degradation={10*np.log10(E20_X/E20Zv):.3f} dB (Thm 1: <1.1 dB)")

print(f"\n-- kappa overestimation (Thm 2) --")
for snr in [0,10,20,30]:
    s2=np.abs(alpha_s)**2*P_X/10**(snr/10); se2=np.abs(alpha_s)**2*sd2v+s2
    ct=s2/(2*np.abs(alpha_s)**2*(2*np.pi*delta_f)**2*E20Zv)
    ck=se2/(2*np.abs(alpha_s)**2*np.abs(aB_v)**2*(2*np.pi*delta_f)**2*E20_X)
    print(f"  SNR={snr:2d} dB: {ck/ct:.2f}x ({10*np.log10(ck/ct):+.1f} dB)")

print(f"\n-- Velocity floors --")
for beta in beta_list:
    print(f"  beta={beta:4d} Hz: {pn_data[beta]['floor']:.3f} m/s")

print(f"\n-- Bidirectional asymmetry --")
for i,snr in enumerate(snr_plot):
    print(f"  SNR={snr}: PA {ps[i]:.2f}/{pc[i]:.2f} dB, "
          f"PN {ns[i]:.2f}/{nc[i]:.2f} dB ({ns[i]/nc[i]:.0f}x)")

print(f"\n-- Joint PA+PN verification (Fig 6a) --")
for beta in beta_jv:
    dv = np.max(joint_vel[beta]) - np.min(joint_vel[beta])
    print(f"  beta={beta:3d} Hz: max deviation = {dv:.5f} m/s "
          f"({'< 0.001' if dv < 0.001 else f'{dv:.4f}'} m/s)")

print(f"\n-- DPD sensitivity (Fig 6b) --")
for edB in [-35, -30, -25, -20, -15, -10]:
    idx = np.argmin(np.abs(error_dB - edB))
    print(f"  Error={edB:3d} dB: overhead = {overhead_dB_arr[idx]:.2f} dB")

print(f"\n-- Design map corners (SNR={snr_d} dB) --")
for IBO in [3, 5, 8]:
    for beta in [50, 100, 500]:
        ji = np.argmin(np.abs(ibo_grid-IBO))
        bi = np.argmin(np.abs(beta_grid-beta))
        print(f"  IBO={IBO}, beta={beta}: vel={vel_crb[bi,ji]:.2f} m/s, "
              f"rate={comm_rate[bi,ji]:.2f} b/s/Hz")

print("\n" + "="*60)
print("ALL DONE. Outputs in figs/:")
print("  fig2_pa_analysis.pdf/png")
print("  fig3_pn_analysis.pdf/png")
print("  fig4_design_map.pdf/png")
print("  fig5_pareto_asymmetry.pdf/png")
print("="*60)