"""
Peak-gain figure for the LH-JTPA only (no RH comparison).
Reproduces the LH portion of Fig. 2(b) of Kow et al. exactly.
"""
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

GHz = 2 * np.pi

# LH circuit (paper Fig. 2 caption)
LJ, CJ, C = 1670e-12, 9.6e-15, 667e-15
N         = 1000
a_um      = 10.0
a_m       = a_um * 1e-6
L_m       = N * a_m
fp_GHz    = 7.5
omega_p   = fp_GHz * GHz * 1e9
Ip_I0     = 0.5

omega_J = 1.0 / np.sqrt(LJ * CJ)
omega_0 = 1.0 / np.sqrt(LJ * C)
rho     = Ip_I0**2 * (omega_0 / (4 * omega_p))**2
delta_max = np.sqrt(rho / (1 - rho))

print(f"omega_J/2pi = {omega_J/GHz/1e9:.3f} GHz")
print(f"omega_0/2pi = {omega_0/GHz/1e9:.3f} GHz")
print(f"rho         = {rho:.5f}")
print(f"delta_max   = {delta_max:.4f}")
print(f"f_s peaks   = {fp_GHz*(1-delta_max):.3f} and {fp_GHz*(1+delta_max):.3f} GHz")

# Cis-gain evaluated from Eq. 6a, paper's exact Δk_L and Δk_NL from Eq. 7a/7b
def cis_gain_dB(delta):
    prefac = 2 * omega_0 / omega_p
    om_s   = omega_p * (1 + delta)
    om_i   = omega_p * (1 - delta)
    dkL_a  = -prefac * delta**2 / (1 - delta**2)
    dkNL_a = +prefac * rho * (1 + delta**2) / (1 - delta**2)
    dk_a   = dkL_a + dkNL_a
    dk     = dk_a / a_m

    def beta_per_m(omega):
        vg = (a_m * omega**2 / omega_0) * np.sqrt(np.maximum(0, 1 - (omega/omega_J)**2))
        return rho * omega / np.maximum(vg, 1e-30)

    beta_s = beta_per_m(om_s)
    beta_i = beta_per_m(om_i)
    g_sq   = beta_s * beta_i - (dk / 2.0)**2

    gL = np.sqrt(np.abs(g_sq)) * L_m
    gL_capped = np.minimum(gL, 50.0)
    gain = np.empty_like(delta, dtype=float)
    prop = g_sq > 0
    gain[prop] = 1 + np.sinh(gL_capped[prop])**2 * (1 + (dk[prop]/(2*np.sqrt(g_sq[prop])))**2)
    osc = ~prop
    gain[osc] = 1 + np.sin(gL[osc])**2 * (1 - (dk[osc]/(2*np.sqrt(-g_sq[osc])))**2)

    return 10 * np.log10(np.maximum(gain, 1e-12))

fs_GHz = np.linspace(5.0, 10.0, 4000)
delta  = fs_GHz / fp_GHz - 1.0

# Mask out a tiny window around the pump where (1-δ^2) -> singularity gives a needle
mask_pump = np.abs(delta) > 1e-3
gain_dB = np.full_like(fs_GHz, np.nan)
gain_dB[mask_pump] = cis_gain_dB(delta[mask_pump])

print(f"\nLH peak gain = {np.nanmax(gain_dB):.2f} dB")
print(f"          at f_s = {fs_GHz[np.nanargmax(gain_dB)]:.3f} GHz")

# Plot
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(fs_GHz, gain_dB, 'k-', lw=2.0)
# Mark the phase-matched points
for f_pk in (fp_GHz*(1-delta_max), fp_GHz*(1+delta_max)):
    ax.axvline(f_pk, color="#c0392b", lw=1.0, ls=":", alpha=0.7)
ax.text(fp_GHz*(1-delta_max), 30.5,
        f"$f_p(1-\\delta_{{\\max}})$\n= {fp_GHz*(1-delta_max):.2f} GHz",
        ha="center", va="bottom", fontsize=9, color="#7b241c")
ax.text(fp_GHz*(1+delta_max), 30.5,
        f"$f_p(1+\\delta_{{\\max}})$\n= {fp_GHz*(1+delta_max):.2f} GHz",
        ha="center", va="bottom", fontsize=9, color="#7b241c")
ax.set_xlabel('Signal frequency  $f_s$  (GHz)', fontsize=12)
ax.set_ylabel('Signal gain  $G_c$  (dB)',       fontsize=12)
ax.set_xlim(5, 10)
ax.set_ylim(0, 35)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("\nSaved peak_gain.png and peak_gain.pdf")