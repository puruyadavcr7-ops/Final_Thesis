import numpy as np
import matplotlib.pyplot as plt

# --- 1. Define Circuit Parameters ---
Lj = 1989.4e-12    # Henries
Cj = 88.4e-15      # Farads
C  = 795.8e-15     # Farads
a  = 10e-6         # Unit cell length (meters)
Nc = 1650          # Number of unit cells
x_len = Nc * a     # Total length of the JTL

I_ratio = 0.5      # Ip / I0 for both pumps

# --- 2. Define Frequencies ---
fp1 = 8.38e9
fp2 = 11.22e9
wp1 = 2 * np.pi * fp1
wp2 = 2 * np.pi * fp2

w0 = 1 / np.sqrt(Lj * C)
wJ = 1 / np.sqrt(Lj * Cj)

# Signal frequency range (7 GHz to 13 GHz to match Fig 4)
fs = np.linspace(7e9, 13e9, 1000)
ws = 2 * np.pi * fs
wi = wp1 + wp2 - ws  # Energy conservation for idler

# --- 3. Fundamental Functions ---
def calc_k(w):
    return (w0 / (a * w)) * np.sqrt(1 - (w / wJ)**2)

def calc_vg(w):
    return -(a * w**2 / w0) * np.sqrt(1 - (w / wJ)**2)

# --- 4. Calculate Phase Mismatch Components ---
# Nonlinear mixing coefficients for pumps
rho1 = 0.5 * (I_ratio**2) * (w0 / (4 * wp1))**2
rho2 = 0.5 * (I_ratio**2) * (w0 / (4 * wp2))**2

# Pump modulation coefficients
alpha_p1 = (2/3) * (wp1 / calc_vg(wp1)) * (rho1 + 2 * rho2)
alpha_p2 = (2/3) * (wp2 / calc_vg(wp2)) * (rho2 + 2 * rho1)

# Signal/Idler modulation coefficients
alpha_s = (rho1 + rho2) * (2 * ws / calc_vg(ws))
alpha_i = (rho1 + rho2) * (2 * wi / calc_vg(wi))

beta_s = np.sqrt(rho1 * rho2) * (2 * ws / calc_vg(ws))
beta_i = np.sqrt(rho1 * rho2) * (2 * wi / calc_vg(wi))

# Wave vector mismatches
dk_L = calc_k(wp1) + calc_k(wp2) - calc_k(ws) - calc_k(wi)
dk_NL = alpha_p1 + alpha_p2 - alpha_s - alpha_i
dk_tot = dk_L + dk_NL

# --- 5. Calculate Cis-Gain (Gc) ---
# Use complex types to handle regimes where the mismatch is large (g becomes imaginary)
g_tilde = np.sqrt(beta_s * beta_i - (dk_tot / 2)**2 + 0j)

# Calculate gain using the analytical formula
term = (np.sinh(g_tilde * x_len)**2) * (1 + (dk_tot / (2 * g_tilde))**2)
Gc = 1 + np.real(term)
Gc_dB = 10 * np.log10(Gc)

# --- 6. Plotting ---
# Convert wavevectors from m^-1 to 10^-3 um^-1 for the y-axis (multiply by 1e-3)
scale_factor = 1e-2

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

# Subplot (a): Signal Gain
ax1.plot(fs / 1e9, Gc_dB, 'k-', linewidth=1.5)
ax1.set_ylabel('Signal Gain (dB)', fontsize=12)
ax1.set_ylim([0, 25])
ax1.set_yticks([0, 5, 10, 15, 20, 25])
ax1.set_xticks([8,10,12])
ax1.grid(True, linestyle='--', alpha=0.5)

# Subplot (b): Wave Vector Mismatch
ax2.plot(fs / 1e9, dk_tot * scale_factor, 'purple', label=r'$\Delta k$')
ax2.plot(fs / 1e9, dk_L * scale_factor, 'blue', label=r'$\Delta k_L$')
ax2.plot(fs / 1e9, dk_NL * scale_factor, 'red', label=r'$\Delta k_{NL}$')

# Add markers for the pump frequencies and ZDF
ax2.plot([fp1 / 1e9, 9.8, fp2 / 1e9], [0, 0, 0], 'bo', markersize=5) 
ax2.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)

ax2.set_xlabel('Signal Frequency (GHz)', fontsize=12)
ax2.set_ylabel(r'Wave vector mismatch ($\times 10^{-3} \mu m^{-1}$)', fontsize=12)
ax2.set_ylim([-10, 10])
ax2.set_yticks([-5,0,5])
ax2.set_xticks([8,10,12])
ax2.legend(loc='upper right', frameon=False, fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.5)



plt.tight_layout()
plt.show()