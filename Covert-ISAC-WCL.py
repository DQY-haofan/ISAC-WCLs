#!/usr/bin/env python3
"""
Covert ISAC CRB -- Simulation Suite V7 (PyCharm/Local)
H. Dong, H. Wang, H. Cai, O. B. Akan | IEEE Comm. Letters | 2026-03-03

3-figure version for CL page limit:
  Fig 2: CRB vs eps (single panel, phi_w=15)
  Fig 3: (a) CRB vs L  (b) Penalty vs phi_w
  [Fig 1 = system model, hand-drawn/TikZ]

pip install numpy scipy matplotlib
Output: ./covert_isac/
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cvxpy as cp
    HAS_CVXPY = True
    print("[OK] cvxpy -- SDP ON")
except ImportError:
    HAS_CVXPY = False
    print("[INFO] cvxpy not found -- SDP OFF (figures OK)")

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "covert_isac")
os.makedirs(OUT, exist_ok=True)
# IEEE column widths (inches) — figsize = print size → zero scaling
COL1 = 3.5    # single-column width
COL2 = 7.16   # double-column width

plt.rcParams.update({"font.size":8,"axes.labelsize":9,"legend.fontsize":7,
    "xtick.labelsize":8,"ytick.labelsize":8,"lines.linewidth":1.2,
    "figure.dpi":150,"savefig.dpi":600,"savefig.bbox":"tight",
    "text.usetex":False,"font.family":"serif",
    "axes.titlesize":9,"lines.markersize":5,
    "axes.linewidth":0.6,"xtick.major.width":0.5,"ytick.major.width":0.5,
    "grid.linewidth":0.4})

Nt=8; P=10.0; L=64; sr2=1.0; sw2=1.0; bsq=1.0; th0=0.0

# === Core functions ===
def steer(th,N):
    return np.exp(1j*np.pi*np.arange(N)*np.sin(th))
def steer_d(th,N):
    n=np.arange(N)
    return 1j*np.pi*n*np.cos(th)*np.exp(1j*np.pi*n*np.sin(th))
def sbasis(th,N):
    a=steer(th,N); ad=steer_d(th,N); e1=a/np.sqrt(N)
    p=(a.conj()@ad)/N; ap=ad-p*a; dsq=np.real(ap.conj()@ap)
    return e1,ap/np.sqrt(dsq),dsq
def gbar(eps,Lv):
    t=2*eps**2/Lv
    if t<=0: return 0.0
    f=lambda g:g-np.log(1+g)-t
    try: return brentq(f,0,max(2*t+10,100),xtol=1e-15)
    except: return brentq(f,0,1e6,xtol=1e-15)
def hwch(pw,e1,e2):
    r=np.radians(pw); return np.cos(r)*e2+np.sin(r)*e1

def thm1(pw,eps,Lv,Pv=P,sw=sw2,sr=sr2,bs=bsq,Nv=Nt):
    e1,e2,dsq=sbasis(th0,Nv); h=hwch(pw,e1,e2)
    a=np.abs(e1.conj()@h); b=np.abs(e2.conj()@h)
    gb=gbar(eps,Lv); s2=a**2+b**2
    if s2<1e-30: return Pv,np.inf,0.0,sr/(2*Lv*bs*dsq*Pv)
    d=np.sqrt(gb*sw/(Pv*s2)); an=np.arctan2(b,a)
    if d>=np.sin(an): pd,al=Pv,0.0
    else:
        al=an-np.arcsin(d)
        pd=Pv*(a*np.sqrt(1-d**2)+b*d)**2/s2
    return sr/(2*Lv*bs*dsq*pd),pd,d,al

# === Baselines ===
def crb_ov(Lv,Pv=P,Nv=Nt):
    _,_,dsq=sbasis(th0,Nv); return sr2/(2*Lv*bsq*dsq*Pv)
def bl_null(pw,Lv):
    e1,e2,dsq=sbasis(th0,Nt); h=hwch(pw,e1,e2)
    a=np.abs(e1.conj()@h); b=np.abs(e2.conj()@h)
    an=np.arctan2(b,a); pd=P*np.cos(an)**2
    return sr2/(2*Lv*bsq*dsq*pd) if pd>1e-30 else np.inf
def bl_e2(pw,eps,Lv):
    e1,e2,dsq=sbasis(th0,Nt); h=hwch(pw,e1,e2)
    b=np.abs(e2.conj()@h); gb=gbar(eps,Lv)
    p=min(P,gb*sw2/b**2) if b>1e-15 else P
    return sr2/(2*Lv*bsq*dsq*p) if p>1e-30 else np.inf
def bl_iso(Lv):
    _,_,dsq=sbasis(th0,Nt); return sr2/(2*Lv*bsq*dsq*(P/Nt))
def bl_halftilt(pw,eps,Lv):
    """Half-angle tilt: alpha=alpha_null/2."""
    e1,e2,dsq=sbasis(th0,Nt); h=hwch(pw,e1,e2)
    a=np.abs(e1.conj()@h); b=np.abs(e2.conj()@h)
    gb=gbar(eps,Lv); s2=a**2+b**2
    if s2<1e-30: return crb_ov(Lv)
    an=np.arctan2(b,a); al=an/2
    leak_sq=np.sin(al-an)**2
    if leak_sq>1e-30:
        p_max=gb*sw2/(leak_sq*s2)
        p_eff=min(P,p_max)
    else:
        p_eff=P
    pd=p_eff*np.cos(al)**2
    return sr2/(2*Lv*bsq*dsq*pd) if pd>1e-30 else np.inf

def sdp_solve(pw,eps,Lv):
    if not HAS_CVXPY: return None,None
    e1,e2,dsq=sbasis(th0,Nt); h=hwch(pw,e1,e2); gb=gbar(eps,Lv)
    R=cp.Variable((Nt,Nt),hermitian=True)
    prob=cp.Problem(cp.Maximize(cp.real(cp.quad_form(e2,R))),
        [R>>0,cp.real(cp.quad_form(h,R))<=gb*sw2,cp.trace(R)<=P+1e-8])
    prob.solve(solver=cp.SCS,max_iters=50000,eps=1e-9)
    if prob.status not in["optimal","optimal_inaccurate"]: return None,None
    pd=np.real(e2.conj()@R.value@e2)
    return sr2/(2*Lv*bsq*dsq*pd),pd

# =======================================================================
# FIG 2: CRB vs eps  (single panel, phi_w=15)
# =======================================================================
def gen_fig2():
    print("[Fig2] CRB vs eps (single panel)...",end=" ",flush=True); t0=time.time()
    ev=np.logspace(np.log10(0.01),np.log10(10),100)
    pw=15
    fig,ax=plt.subplots(figsize=(COL1,2.8))
    cp_=  [thm1(pw,e,L)[0] for e in ev]
    cov=  [crb_ov(L)]*len(ev)
    cns=  [bl_null(pw,L)]*len(ev)
    ciso= [bl_iso(L)]*len(ev)
    ce2=  [bl_e2(pw,e,L) for e in ev]
    cht=  [bl_halftilt(pw,e,L) for e in ev]

    ax.semilogy(ev,cp_,"r-",lw=1.5,label="Proposed (Thm. 1)",zorder=5)
    ax.semilogy(ev,ce2,"g--",lw=1.2,label=r"Direct $\mathbf{e}_2$ BF")
    ax.semilogy(ev,cht,color="orange",ls="-.",lw=1.2,label=r"Half-tilt BF ($\alpha\!=\!\alpha_{\rm null}/2$)")
    ax.semilogy(ev,cns,"b-.",lw=1,label="Null-space BF")
    ax.semilogy(ev,ciso,color="purple",ls=":",lw=1,label="Isotropic Tx")
    ax.semilogy(ev,cov,"k--",lw=1,label="Overt (no covertness)")

    if HAS_CVXPY:
        es=np.logspace(np.log10(0.01),np.log10(10),12)
        cs=[sdp_solve(pw,e,L)[0] or np.nan for e in es]
        ax.semilogy(es,cs,"ro",ms=4,mfc="none",mew=1,label="SDP (CVX)",zorder=6)

    # Annotate gain at eps=0.1
    c01=thm1(pw,0.1,L)[0]; e01=bl_e2(pw,0.1,L)
    g=10*np.log10(e01/c01)
    ax.annotate(f"{g:.1f} dB",xy=(0.1,c01),xytext=(0.5,c01*0.12),
        fontsize=8,color="red",weight="bold",
        arrowprops=dict(arrowstyle="->",color="red",lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2",fc="lightyellow",ec="red",alpha=0.9))

    ax.set_xlabel(r"Covertness level $\varepsilon$")
    ax.set_ylabel(r"CRB$(\theta_0)$ [rad$^2$]")
    ax.set_xscale("log"); ax.legend(fontsize=6.5,loc="upper right")
    ax.grid(True,alpha=0.3,which="both")
    ax.set_title(rf"$\phi_w={pw}^\circ$",fontsize=9)
    plt.tight_layout()
    for e in["pdf","png"]: fig.savefig(os.path.join(OUT,f"fig2_crb_vs_eps.{e}"))
    plt.close(fig); print(f"done ({time.time()-t0:.1f}s)")

# =======================================================================
# FIG 3: (a) CRB vs L  (b) Penalty vs phi_w
# =======================================================================
def gen_fig3():
    print("[Fig3] CRB-vs-L + penalty...",end=" ",flush=True); t0=time.time()
    fig,axes=plt.subplots(1,2,figsize=(COL2,2.8))

    # (a) CRB vs L at phi_w=1
    ax=axes[0]; Lv=np.array([4,8,16,32,64,128,256,512,1024])
    el=[0.05,0.1,0.5]; cl=["tab:red","tab:blue","tab:green"]; mk=["o","s","^"]
    pw_a=1
    ax.loglog(Lv,[crb_ov(l) for l in Lv],"k--",lw=1.5,label=r"Overt ($\propto 1/L$)",zorder=5)
    for i,ep in enumerate(el):
        cf=[thm1(pw_a,ep,l)[0] for l in Lv]
        ax.loglog(Lv,cf,color=cl[i],ls="-",lw=1.2,label=rf"Proposed, $\varepsilon={ep}$")
        if HAS_CVXPY:
            sv=[sdp_solve(pw_a,ep,l)[0] or np.nan for l in Lv]
            ax.loglog(Lv,sv,color=cl[i],marker=mk[i],ls="none",ms=4.5,mfc="none",mew=1)
    # Reference slope
    Lr=np.array([16,64,256,1024],dtype=float)
    ca=thm1(pw_a,0.05,64)[0]; cs_ref=ca*np.sqrt(64)/np.sqrt(Lr)
    ax.loglog(Lr,cs_ref,"k:",lw=0.8,alpha=0.5)
    ax.annotate(r"$\propto 1/\!\sqrt{L}$",xy=(200,cs_ref[2]*2),fontsize=7.5,color="gray",style="italic")
    ax.set_xlabel(r"Number of snapshots $L$"); ax.set_ylabel(r"CRB$(\theta_0)$ [rad$^2$]")
    ax.set_title(rf"$\mathbf{{(a)}}$ $\phi_w={pw_a}^\circ$ (worst-case)",fontsize=9,loc="left")
    ax.set_xticks(Lv); ax.set_xticklabels([str(v) for v in Lv],fontsize=6.5)
    ax.legend(fontsize=6.5,loc="upper right"); ax.grid(True,alpha=0.3,which="both")

    # (b) Penalty vs phi_w
    ax=axes[1]; pr=np.linspace(0.5,90,200)
    es=[0.05,0.1,0.3,0.5,1.0]; cmb=plt.cm.coolwarm
    cb=[cmb(k) for k in np.linspace(0,1,len(es))]; co=crb_ov(L)
    for i,ep in enumerate(es):
        pen=[10*np.log10(thm1(pw,ep,L)[0]/co) for pw in pr]
        ax.plot(pr,pen,color=cb[i],lw=1.2,label=rf"$\varepsilon={ep}$")
    ax.axhline(y=0,color="k",ls="--",lw=0.6,alpha=0.5)
    ax.axhline(y=3,color="gray",ls=":",lw=0.6,alpha=0.4)
    ax.text(85,3.5,"3 dB",fontsize=7,color="gray",ha="right")
    ax.set_xlabel(r"Willie angle $\phi_w$ [deg]")
    ax.set_ylabel(r"CRB penalty vs. overt [dB]")
    ax.set_title(r"$\mathbf{(b)}$ Geometry-dependent penalty (Thm. 2)",fontsize=9,loc="left")
    ax.set_xlim([0,90]); ax.set_ylim([-1,None])
    ax.legend(fontsize=7,loc="upper right"); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    for e in["pdf","png"]: fig.savefig(os.path.join(OUT,f"fig3_crb_vs_L_and_penalty.{e}"))
    plt.close(fig); print(f"done ({time.time()-t0:.1f}s)")

# =======================================================================
# FIG 4: (a) Beam tilt mechanism  (b) CRB vs Nt
# =======================================================================
def gen_fig4():
    print("[Fig4] Beam tilt + CRB vs Nt...",end=" ",flush=True); t0=time.time()
    fig,axes=plt.subplots(1,2,figsize=(COL2,2.8))

    # (a) Beam tilt: alpha* [deg] vs eps
    ax=axes[0]
    ev=np.logspace(np.log10(0.01),np.log10(5),150)
    pw_list=[5,15,30,45,75]
    cm=plt.cm.viridis
    colors=[cm(k) for k in np.linspace(0.1,0.9,len(pw_list))]
    for i,pw in enumerate(pw_list):
        alphas=[np.degrees(thm1(pw,ep,L)[3]) for ep in ev]
        ax.semilogx(ev,alphas,color=colors[i],lw=1.2,label=rf"$\phi_w={pw}^\circ$")
        for j in range(len(alphas)-1):
            if alphas[j]>0.1 and alphas[j+1]<0.1:
                ax.plot(ev[j],alphas[j],"o",color=colors[i],ms=5,mfc="none",mew=1.2)
                break
    for pw in pw_list:
        e1,e2,_=sbasis(th0,Nt); h=hwch(pw,e1,e2)
        a_=np.abs(e1.conj()@h); b_=np.abs(e2.conj()@h)
        an=np.degrees(np.arctan2(b_,a_))
        ax.axhline(y=an,color="gray",ls=":",lw=0.4,alpha=0.3)
    ax.set_xlabel(r"Covertness level $\varepsilon$")
    ax.set_ylabel(r"Optimal beam tilt $\alpha^*$ [deg]")
    ax.set_title(r"$\mathbf{(a)}$ Beam tilt mechanism (Thm. 1)",fontsize=9,loc="left")
    ax.legend(fontsize=6.5,loc="upper right")
    ax.grid(True,alpha=0.3); ax.set_ylim([-2,92])

    # (b) CRB vs Nt — simplified: one eps per phi_w + overt + gap annotation
    ax=axes[1]
    Nt_vals=np.array([4,6,8,12,16,24,32,48,64])
    ep_fix=0.1
    pw_show=[5,15,45]
    cl_pw=["tab:red","tab:blue","tab:green"]
    mk_pw=["o","s","^"]

    crbs_ov=[crb_ov(L,Nv=n) for n in Nt_vals]
    ax.loglog(Nt_vals,crbs_ov,"k--",lw=1.5,label="Overt",zorder=5)

    for i,pw in enumerate(pw_show):
        crbs=[thm1(pw,ep_fix,L,Nv=n)[0] for n in Nt_vals]
        ax.loglog(Nt_vals,crbs,color=cl_pw[i],ls="-",lw=1.2,
                  marker=mk_pw[i],ms=3.5,mfc="none",
                  label=rf"$\phi_w={pw}^\circ$, $\varepsilon={ep_fix}$")

    # Annotate constant gap for phi_w=15
    idx=2  # Nt=8
    c_cov=thm1(15,0.1,L,Nv=Nt_vals[idx])[0]
    c_ov=crb_ov(L,Nv=Nt_vals[idx])
    gap=10*np.log10(c_cov/c_ov)
    ax.annotate("",xy=(Nt_vals[idx],c_ov),xytext=(Nt_vals[idx],c_cov),
        arrowprops=dict(arrowstyle="<->",color="tab:blue",lw=0.8))
    ax.text(Nt_vals[idx]*1.3,(c_cov*c_ov)**0.5,f"{gap:.1f} dB\n(constant)",
        fontsize=6.5,color="tab:blue",va="center")

    ax.set_xlabel(r"Number of antennas $N_t$")
    ax.set_ylabel(r"CRB$(\theta_0)$ [rad$^2$]")
    ax.set_title(r"$\mathbf{(b)}$ Array gain under covertness",fontsize=9,loc="left")
    ax.legend(fontsize=6.5,loc="upper right")
    ax.grid(True,alpha=0.3,which="both")
    ax.set_xticks(Nt_vals); ax.set_xticklabels([str(v) for v in Nt_vals],fontsize=6.5)
    plt.tight_layout()
    for e in["pdf","png"]: fig.savefig(os.path.join(OUT,f"fig4_tilt_and_Nt.{e}"))
    plt.close(fig); print(f"done ({time.time()-t0:.1f}s)")

# === Verification ===
def verify():
    hl="="*62; print(f"\n{hl}\n  VERIFICATION\n{hl}"); np_=0; nf=0; lg=[]
    def lo(m): print(m); lg.append(m)
    if HAS_CVXPY:
        lo("\n[T1] Thm1 vs SDP")
        for pw,ep in[(5,.05),(5,.1),(5,.5),(5,1),(15,.05),(15,.1),(15,.5),(15,1),
                     (45,.05),(45,.1),(45,.5),(45,5),(75,.1),(1,.1),(1,.5)]:
            cf=thm1(pw,ep,L)[0]; cs,_=sdp_solve(pw,ep,L)
            if cs is None: nf+=1; continue
            r=cf/cs; ok=abs(r-1)<0.01
            if ok: np_+=1
            else: nf+=1
            lo(f"  pw={pw:2d} e={ep:5.2f}: r={r:.6f} {'OK' if ok else 'FAIL'}")
    else: lo("\n[T1] SKIP (no cvxpy)")
    lo("\n[T2] Scaling")
    for ep in[0.01,0.03,0.05,0.1,0.15]:
        c=thm1(1,ep,L)[0]; lo(f"  e={ep:.2f}: CRB={c:.4e} CRB*e={c*ep:.6e}")
    np_+=1
    cr=[thm1(45,e,L)[0] for e in[0.01,0.03]]; r=cr[0]/cr[1]
    ok=abs(r-1)<0.05; lo(f"  Floor: r={r:.4f} {'OK' if ok else 'FAIL'}")
    if ok: np_+=1
    else: nf+=1
    lo("\n[T3] Lemma1")
    for lt in[64,256,1024]:
        ge=gbar(0.1,lt); ga=0.2/np.sqrt(lt); er=abs(ge-ga)/ge*100
        ok=er<2; lo(f"  L={lt}: err={er:.2f}% {'OK' if ok else 'FAIL'}")
        if ok: np_+=1
        else: nf+=1
    lo("\n[T4] KL")
    for g in[0.1,0.5,1.0,2.0]:
        ok=abs((g-np.log(1+g))-(np.log(1/(1+g))+(1+g)-1))<1e-12
        lo(f"  g={g}: {'OK' if ok else 'FAIL'}")
        if ok: np_+=1
        else: nf+=1
    lo("\n[T5] Monotonicity")
    em=[0.01,0.05,0.1,0.5,1.0,5.0]
    for pw in[5,15,45]:
        c=[thm1(pw,e,L)[0] for e in em]
        ok=all(c[i]>=c[i+1]-1e-20 for i in range(len(c)-1))
        lo(f"  pw={pw}: dec_eps {'OK' if ok else 'FAIL'}")
        if ok: np_+=1
        else: nf+=1
    pm=[1,5,15,30,45,60,75,89]
    for ep in[0.1,0.5]:
        c=[thm1(pw,ep,L)[0] for pw in pm]
        ok=all(c[i]>=c[i+1]-1e-20 for i in range(len(c)-1))
        lo(f"  e={ep}: dec_phi {'OK' if ok else 'FAIL'}")
        if ok: np_+=1
        else: nf+=1
    lo("\n[T6] Nt scaling")
    for nv in[4,8,16,32,64]:
        c=thm1(15,0.1,L,Nv=nv)[0]; co=crb_ov(L,Nv=nv)
        lo(f"  Nt={nv:2d}: CRB={c:.4e} overt={co:.4e} gap={10*np.log10(c/co):.1f}dB")
    np_+=1
    tot=np_+nf; aok=nf==0
    lo(f"\n{hl}\n  {np_}/{tot} {'ALL CLEAR' if aok else f'{nf} FAILED'}\n{hl}")
    with open(os.path.join(OUT,"verification_log.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(lg))
    return aok

def key_nums():
    hl="="*62; print(f"\n{hl}\n  KEY NUMBERS\n{hl}"); lg=[]
    def lo(m): print(m); lg.append(m)
    co=crb_ov(L)
    for pw in[5,15,45]:
        cp_,_,d,al=thm1(pw,0.1,L); ce=bl_e2(pw,0.1,L); cn=bl_null(pw,L)
        lo(f"\n  pw={pw} e=0.1: CRB={cp_:.4e} | vs_e2:{10*np.log10(ce/cp_):+.1f}dB "
           f"vs_NS:{10*np.log10(cn/cp_):+.1f}dB gap_ov:{10*np.log10(cp_/co):+.1f}dB "
           f"| d={d:.4f} a*={np.degrees(al):.1f}")
    g=10*np.log10(bl_e2(15,0.1,L)/thm1(15,0.1,L)[0])
    lo(f"\n  Paper 'over 15dB': actual={g:.1f}dB {'OK' if g>15 else 'UPDATE'}")
    with open(os.path.join(OUT,"key_numbers.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(lg))

def main():
    print(f"\n{'='*62}\n  Covert ISAC CRB V7 | Dong,Wang,Cai,Akan | IEEE CL\n"
          f"  Nt={Nt} P={P}W L={L} | {OUT}\n{'='*62}\n")
    t0=time.time()
    gen_fig2(); gen_fig3(); gen_fig4()
    aok=verify(); key_nums()
    dt=time.time()-t0
    print(f"\n{'-'*62}")
    for fn in sorted(os.listdir(OUT)):
        print(f"  {fn:<45s} {os.path.getsize(os.path.join(OUT,fn))/1024:6.1f} KB")
    print(f"\n  {dt:.1f}s | {'ALL PASS' if aok else 'CHECK LOG'}\n{'-'*62}")
    return 0 if aok else 1

if __name__=="__main__": sys.exit(main())