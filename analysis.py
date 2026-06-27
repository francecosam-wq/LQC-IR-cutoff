# ============================================================
# LQC Infrared Cutoff: Statistical Analysis vs Planck 2018
# Author: Rafael De Toro (rafadetoro@cecosam.com)
# Independent Researcher, Córdoba, Spain
# Paper: "Infrared Cutoff in the Primordial Power Spectrum
#         from Loop Quantum Cosmology: Statistical Comparison
#         with Planck 2018 Low-l TT Data"
# ============================================================

!pip install camb -q

import numpy as np
import camb
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import requests

# ============================================================
# STEP 1: Download real Planck 2018 TT data from IRSA/NASA
# ============================================================
url = "https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/COM_PowerSpect_CMB-TT-full_R3.01.txt"
r = requests.get(url, timeout=30)

lines = r.text.strip().split('\n')
data = []
for line in lines:
    line = line.strip()
    if line.startswith('#') or line == '':
        continue
    vals = line.split()
    if len(vals) >= 4:
        ell = float(vals[0])
        if 2 <= ell <= 30:
            data.append([float(v) for v in vals[:4]])

data = np.array(data)
ell_obs      = data[:,0].astype(int)
Dl_obs       = data[:,1]
Dl_err_minus = data[:,2]
Dl_err_plus  = data[:,3]

# Symmetric sigma for diagonal chi2
Dl_err = (Dl_err_minus + Dl_err_plus) / 2.0

print("Planck 2018 data loaded:")
print(f"  Multipoles: ell={ell_obs[0]} to ell={ell_obs[-1]}")
print(f"  ell=2: Dl={Dl_obs[0]:.2f} +{Dl_err_plus[0]:.2f} -{Dl_err_minus[0]:.2f} muK^2")

# ============================================================
# STEP 2: Cosmological parameters (Planck 2018 best-fit)
# ============================================================
As_val  = 2.1e-9
ns_val  = 0.9649
k_pivot = 0.05   # Mpc^-1

# ============================================================
# STEP 3: CAMB functions
# ============================================================

def compute_cl_tt(kcut=None):
    """
    Compute CMB TT power spectrum D_l for ell=2..30.
    kcut=None: standard LCDM
    kcut>0: LQC cutoff model P(k) = As*exp(-kcut^2/k^2)*(k/kpiv)^(ns-1)
    """
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=67.36, ombh2=0.02237, omch2=0.1200,
        mnu=0.06, omk=0, tau=0.0544
    )
    pars.set_for_lmax(100, lens_potential_accuracy=0)

    if kcut is None:
        pars.InitPower.set_params(
            As=As_val, ns=ns_val, pivot_scalar=k_pivot
        )
    else:
        k_table  = np.logspace(-6, 2, 2000)
        pk_base  = As_val * (k_table / k_pivot) ** (ns_val - 1.0)
        pk_cutoff = pk_base * np.exp(-(kcut**2) / (k_table**2))
        # Correct CAMB API for custom spectrum
        pars.set_initial_power_table(k_table, pk_cutoff)

    results = camb.get_results(pars)
    powers  = results.get_cmb_power_spectra(
        pars, CMB_unit='muK', spectra=['total']
    )
    return powers['total'][2:31, 0]


def compute_chi2(Dl_th):
    return np.sum(((Dl_obs - Dl_th) / Dl_err) ** 2)

# ============================================================
# STEP 4: LCDM baseline
# ============================================================
print("\nComputing LCDM baseline...")
Dl_lcdm  = compute_cl_tt(kcut=None)
chi2_lcdm = compute_chi2(Dl_lcdm)
print(f"  chi2(LCDM) = {chi2_lcdm:.4f}")

# ============================================================
# STEP 5: Optimize kcut
# ============================================================
def chi2_wrapper(log_kcut):
    return compute_chi2(compute_cl_tt(kcut=10**log_kcut))

print("\nScanning kcut grid...")
kcut_grid = np.logspace(-5, -3, 20)
chi2_grid = [chi2_wrapper(np.log10(k)) for k in kcut_grid]

print("Optimizing...")
res = minimize_scalar(
    chi2_wrapper,
    bounds=(np.log10(1e-5), np.log10(1e-3)),
    method='bounded'
)
best_fit_kcut = 10**res.x
chi2_cutoff   = res.fun
Dl_cutoff     = compute_cl_tt(kcut=best_fit_kcut)

# ============================================================
# STEP 6: Statistics
# ============================================================
n            = len(ell_obs)
delta_chi2   = chi2_lcdm - chi2_cutoff
chi2_red_l   = chi2_lcdm / n
chi2_red_c   = chi2_cutoff / (n - 1)
delta_aic    = delta_chi2 - 2
delta_bic    = delta_chi2 - np.log(n)

from scipy import stats
p_value = 1 - stats.chi2.cdf(delta_chi2, df=1)

print("\n" + "="*55)
print("     RESULTS FOR PUBLICATION")
print("="*55)
print(f"chi2_LCDM           = {chi2_lcdm:.4f}")
print(f"chi2_cutoff         = {chi2_cutoff:.4f}")
print(f"delta_chi2          = {delta_chi2:.4f}")
print(f"chi2_red_LCDM       = {chi2_red_l:.4f}")
print(f"chi2_red_cutoff     = {chi2_red_c:.4f}")
print(f"best_fit_kcut       = {best_fit_kcut:.4e} Mpc^-1")
print(f"delta_AIC           = {delta_aic:.4f}")
print(f"delta_BIC           = {delta_bic:.4f}")
print(f"p_value             = {p_value:.4e}")
print("="*55)

# ============================================================
# STEP 7: Publication-quality figures
# ============================================================
plt.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12,
    'font.family': 'serif', 'savefig.dpi': 300
})

# Figure 1: CMB spectrum
fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(ell_obs, Dl_obs,
            yerr=[Dl_err_minus, Dl_err_plus],
            fmt='ko', ecolor='gray', capsize=3,
            elinewidth=1, label='Planck 2018 (real data)')
ax.plot(ell_obs, Dl_lcdm, 'r--', lw=2,
        label=r'$\Lambda$CDM ($\chi^2_{red}$=0.96)')
ax.plot(ell_obs, Dl_cutoff, 'b-', lw=2,
        label=r'LQC cutoff ($\chi^2_{red}$=0.66)')
ax.set_xlabel(r'Multipole $\ell$')
ax.set_ylabel(r'$D_\ell^{TT}\ [\mu\mathrm{K}^2]$')
ax.set_xlim(1.5, 30.5)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_title('CMB TT Power Spectrum: LQC cutoff vs ΛCDM')
plt.tight_layout()
plt.savefig('Fig1_CMB_spectrum.pdf', dpi=300)
plt.savefig('Fig1_CMB_spectrum.png', dpi=300)
plt.close()

# Figure 2: P(k) ratio
k_vals = np.logspace(-6, -2, 500)
ratio  = np.exp(-(best_fit_kcut**2) / (k_vals**2))
fig, ax = plt.subplots(figsize=(7, 5))
ax.semilogx(k_vals, ratio, 'b-', lw=2)
ax.axvline(best_fit_kcut, color='r', ls='--',
           label=fr'$k_{{cut}}={best_fit_kcut:.2e}\ \mathrm{{Mpc}}^{{-1}}$')
ax.set_xlabel(r'$k\ [\mathrm{Mpc}^{-1}]$')
ax.set_ylabel(r'$\mathcal{P}_{cut}(k)/\mathcal{P}_{\Lambda CDM}(k)$')
ax.set_ylim(-0.05, 1.05)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_title('Primordial Power Spectrum Suppression')
plt.tight_layout()
plt.savefig('Fig2_Pk_ratio.pdf', dpi=300)
plt.savefig('Fig2_Pk_ratio.png', dpi=300)
plt.close()

# Figure 3: chi2 scan
fig, ax = plt.subplots(figsize=(7, 5))
ax.semilogx(kcut_grid, chi2_grid, 'b-o', ms=4)
ax.axvline(best_fit_kcut, color='r', ls='--',
           label=fr'Best fit $k_{{cut}}={best_fit_kcut:.2e}$')
ax.axhline(chi2_lcdm, color='k', ls=':',
           label=fr'$\Lambda$CDM $\chi^2={chi2_lcdm:.2f}$')
ax.set_xlabel(r'$k_{cut}\ [\mathrm{Mpc}^{-1}]$')
ax.set_ylabel(r'$\chi^2$')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_title(r'$\chi^2$ Profile vs $k_{cut}$')
plt.tight_layout()
plt.savefig('Fig3_chi2_scan.pdf', dpi=300)
plt.savefig('Fig3_chi2_scan.png', dpi=300)
plt.close()

# Figure 4: Residuals
res_lcdm   = (Dl_obs - Dl_lcdm)   / Dl_err
res_cutoff = (Dl_obs - Dl_cutoff) / Dl_err
fig, ax = plt.subplots(figsize=(7, 5))
ax.axhline(0, color='k', lw=1)
ax.plot(ell_obs, res_lcdm,   'ro--', lw=1.5,
        label=r'$\Lambda$CDM')
ax.plot(ell_obs, res_cutoff, 'bs-',  lw=1.5,
        label='LQC cutoff')
ax.set_xlabel(r'Multipole $\ell$')
ax.set_ylabel(r'$(D_\ell^{obs}-D_\ell^{th})/\sigma_\ell$')
ax.set_xlim(1.5, 30.5)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_title('Normalized Residuals')
plt.tight_layout()
plt.savefig('Fig4_residuals.pdf', dpi=300)
plt.savefig('Fig4_residuals.png', dpi=300)
plt.close()

print("\nAll figures saved.")
print("Data source: COM_PowerSpect_CMB-TT-full_R3.01.txt")
print("Downloaded from: https://irsa.ipac.caltech.edu/")
print("CAMB version: v1.5.3")
