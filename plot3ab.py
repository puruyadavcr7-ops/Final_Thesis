import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

# ==========================================
# 1. Circuit Parameters & Constants
# ==========================================
# Left-handed J-TWPA parameters from the paper
L_J = 1670e-12      # Josephson inductance (H)
C_J = 9.6e-15       # Josephson capacitance (F)
C = 667e-15         # Series capacitance (F)
a = 10e-6           # Unit cell length (m)
N_cells = 800       # Number of unit cells for Fig 3
l_total = N_cells * a # Total length of the JTL

I_p_ratio = 0.5     # Pump current to critical current ratio (Ip / I0)

# Frequencies
omega_J = 1.0 / np.sqrt(L_J * C_J)
omega_0 = 1.0 / np.sqrt(L_J * C)

# ==========================================
# 2. Base Functions (Dispersion & Velocity)
# ==========================================
def k_dispersion(omega):
    """Linear dispersion relation k(omega)"""
    return (omega_0 * np.sqrt(1 - (omega / omega_J)**2)) / (a * omega)

def v_g(omega):
    """Group velocity v_g(omega)"""
    # Negative group velocity for left-handed JTL
    return -(a * omega**2 * np.sqrt(1 - (omega / omega_J)**2)) / omega_0

def rho_coeff(omega_p):
    """Nonlinear mixing coefficient rho"""
    return (I_p_ratio)**2 * (omega_0 / (4 * omega_p))**2

# ==========================================
# 3. Figure 3(a): Small-Signal Gain
# ==========================================
def calculate_gain_profile(omega_p, omega_s_array):
    """Calculate frequency-dependent cis-gain G_c(x) in dB."""
    rho = rho_coeff(omega_p)
    gain_dB = np.zeros_like(omega_s_array)
    
    for i, omega_s in enumerate(omega_s_array):
        # Energy conservation: 2*wp = ws + wi
        omega_i = 2 * omega_p - omega_s
        
        # Skip invalid frequencies (above plasma frequency or negative)
        if omega_s >= omega_J or omega_i >= omega_J or omega_i <= 0 or omega_s <= 0:
            gain_dB[i] = 0
            continue
            
        # Wave vectors
        k_p = k_dispersion(omega_p)
        k_s = k_dispersion(omega_s)
        k_i = k_dispersion(omega_i)
        
        # Group velocities
        vg_p = v_g(omega_p)
        vg_s = v_g(omega_s)
        vg_i = v_g(omega_i)
        
        # Linear and Nonlinear mismatch
        delta_k_L = 2 * k_p - k_s - k_i
        
        alpha_p = rho * omega_p / vg_p
        alpha_s = 2 * rho * omega_s / vg_s
        alpha_i = 2 * rho * omega_i / vg_i
        
        delta_k_NL = 2 * alpha_p - alpha_s - alpha_i
        delta_k = delta_k_L + delta_k_NL
        
        # Nonlinear couplings
        beta_s = rho * omega_s / vg_s
        beta_i = rho * omega_i / vg_i
        
        # Gain coefficient g
        g_squared = beta_s * beta_i - (delta_k / 2)**2
        
        if g_squared > 0:
            g = np.sqrt(g_squared)
            # Cis-gain equation
            Gc = 1 + (np.sinh(g * l_total)**2) * (1 + (delta_k / (2 * g))**2)
        else:
            g = np.sqrt(-g_squared)
            Gc = 1 + (np.sin(g * l_total)**2) * (1 + (delta_k / (2 * g))**2)
            
        gain_dB[i] = 10 * np.log10(Gc) if Gc > 0 else 0
        
    return gain_dB

# ==========================================
# 4. Figure 3(b): Gain Compression (ODE Solver)
# ==========================================
def coupled_waves_ode(x, y, omega_p, omega_s, omega_i, rho):
    """
    Coupled mode equations including signal backaction on the pump.
    y = [A_p, A_s, A_i] (complex amplitudes)
    """
    Ap, As, Ai = y
    
    vg_p = v_g(omega_p)
    vg_s = v_g(omega_s)
    vg_i = v_g(omega_i)
    
    k_p = k_dispersion(omega_p)
    k_s = k_dispersion(omega_s)
    k_i = k_dispersion(omega_i)
    delta_k_L = 2 * k_p - k_s - k_i
    
    # Self and cross-phase modulation coefficients (extracted from S16/S14)
    # Using a generalized normalization for the numerical solver
    alpha_pp = (rho * omega_p / vg_p)
    alpha_ss = (rho * omega_s / vg_s)
    alpha_ii = (rho * omega_i / vg_i)
    
    # Differential equations
    dAp_dx = 1j * Ap * (alpha_pp * np.abs(Ap)**2) + \
             1j * 2 * (rho * omega_p / vg_p) * As * Ai * np.conj(Ap) * np.exp(-1j * delta_k_L * x)
             
    dAs_dx = 1j * As * (2 * alpha_ss * np.abs(Ap)**2) + \
             1j * (rho * omega_s / vg_s) * (Ap**2) * np.conj(Ai) * np.exp(1j * delta_k_L * x)
             
    dAi_dx = 1j * Ai * (2 * alpha_ii * np.abs(Ap)**2) + \
             1j * (rho * omega_i / vg_i) * (Ap**2) * np.conj(As) * np.exp(1j * delta_k_L * x)
             
    return [dAp_dx, dAs_dx, dAi_dx]

def calculate_peak_gain_vs_power(omega_p, input_ratios):
    """Simulate peak gain roll-off vs signal/pump ratio."""
    rho = rho_coeff(omega_p)
    
    # Optimal detuning for peak gain (approximation from Eq. 8)
    delta_max = np.sqrt(rho / (1 - rho))
    omega_s = omega_p * (1 - delta_max)
    omega_i = 2 * omega_p - omega_s
    
    peak_gains = []
    
    for ratio in input_ratios:
        # Initial conditions: normalized Pump=1, Signal=ratio, Idler=0
        y0 = [1.0 + 0j, ratio + 0j, 0.0 + 0j]
        
        sol = solve_ivp(
            fun=lambda x, y: coupled_waves_ode(x, y, omega_p, omega_s, omega_i, rho),
            t_span=(0, l_total),
            y0=y0,
            t_eval=[l_total],
            method='RK45',
            rtol=1e-6, atol=1e-8
        )
        
        # Gain is output signal power / input signal power
        gain_linear = (np.abs(sol.y[1][-1]) / ratio)**2
        peak_gains.append(10 * np.log10(gain_linear))
        
    return np.array(peak_gains)

# ==========================================
# 5. Plotting Routing
# ==========================================
if __name__ == "__main__":
    pump_freqs = [7e9, 8e9, 9e9]
    input_ratios = np.logspace(-4, 1, 60) # Logarithmic x-axis
    styles = ['-', ':', '-.']
    fig, (ax1) = plt.subplots(1, 1, figsize=(8, 6))

    # --- Plot Fig 3(a) ---
    freq_axis = np.linspace(5e9, 11e9, 500)
    styles = ['-', ':', '-.']
    
    for wp, style in zip(pump_freqs, styles):
        gain_curve = calculate_gain_profile(wp * 2 * np.pi, freq_axis * 2 * np.pi)
        ax1.plot(freq_axis / 1e9, gain_curve, color='black', linestyle=style, 
                 label=f'{int(wp/1e9)} GHz')
    
    ax1.set_xlim(5, 11)
    ax1.set_ylim(0, 32)
    ax1.set_ylabel('Signal Gain (dB)', fontsize=12)
    ax1.set_xlabel('Signal Frequency (GHz)', fontsize=12)
    ax1.legend(title=r'$\omega_p / 2\pi$', frameon=False)
    ax1.set_title('(a)', loc='left', fontweight='bold')
    
    plt.figure(figsize=(8, 5))
    
    for wp, style in zip(pump_freqs, styles):
        # 1. Calculate the gain curve
        compression_curve = calculate_peak_gain_vs_power(wp * 2 * np.pi, input_ratios)
        
        # 2. Find the 1 dB compression point
        small_signal_gain = compression_curve[0] # Gain at lowest input power
        target_gain = small_signal_gain - 1.0    # 1 dB drop
        
        # Interpolate to find the exact x-value for the 1 dB drop
        # We invert the curve (x becomes y, y becomes x) for interpolation
        interp_func = interp1d(compression_curve[::-1], input_ratios[::-1], bounds_error=False)
        ratio_1db = interp_func(target_gain)
        
        # 3. Plot the main curve
        plt.plot(input_ratios, compression_curve, color='black', linestyle=style, 
                 label=f'{int(wp/1e9)} GHz')
        
        # 4. Highlight the 1 dB point
        if not np.isnan(ratio_1db):
            plt.plot(ratio_1db, target_gain, 'o', color='orange')
            # Draw vertical line down to x-axis
            plt.vlines(x=ratio_1db, ymin=0, ymax=target_gain, colors='orange', alpha=0.6)
            # Draw horizontal line to y-axis
            plt.hlines(y=target_gain, xmin=1e-4, xmax=ratio_1db, colors='orange', 
                       alpha=0.3, linestyles=':')

    plt.xscale('log')
    plt.xlim(1e-4, 5)
    plt.ylim(0, 32)
    plt.ylabel('Peak Gain (dB)', fontsize=12)
    plt.xlabel(r'$A_s / A_p$', fontsize=12)
    plt.title('Gain Compression in Left-Handed J-TWPA', fontweight='bold')
    plt.legend(title=r'$\omega_p / 2\pi$', frameon=False)
    plt.tight_layout()
    plt.show()