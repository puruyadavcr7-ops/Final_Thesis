import numpy as np
import matplotlib.pyplot as plt

# 1. Define the function for (k_m * a)
def calculate_ka(fm, f0, fJ):
    # Filter the x-values to only those where fm <= fJ to avoid complex numbers (sqrt of negative)
    valid_fm = fm[fm <= fJ]
    
    # Calculate y-values
    # (Using fm instead of omega_m since the 2*pi factors cancel out in the ratios)
    y = (f0 / valid_fm) * np.sqrt(1 - (valid_fm / fJ)**2)
    return valid_fm, y

# 2. Parameters from the table: (f0, fJ, line_style)
parameters = [
    (4.8, 39.7, '-',  r'$\omega_0/2\pi=4.8$ GHz, $\omega_J/2\pi=39.7$ GHz'),
    (4.0, 12.0, ':',  r'$\omega_0/2\pi=4.0$ GHz, $\omega_J/2\pi=12.0$ GHz'),
    (2.0, 24.0, '-.', r'$\omega_0/2\pi=2.0$ GHz, $\omega_J/2\pi=24.0$ GHz')
]

# 3. Setup the x-axis values (omega_m / 2*pi in GHz)
# Start slightly above 0 to avoid division by zero
fm_array = np.linspace(0.1, 40.0, 1000)

# 4. Create the plot
plt.figure(figsize=(8, 6))

for i, (f0, fJ, linestyle, label) in enumerate(parameters):
    # Calculate and plot the main curve
    x_vals, y_vals = calculate_ka(fm_array, f0, fJ)
    plt.plot(x_vals, y_vals, linestyle=linestyle, color='black', linewidth=2, label=label)
    
    # Calculate the zero-dispersion frequency point
    f_ZD = np.sqrt(2/3) * fJ
    y_ZD = (f0 / f_ZD) * np.sqrt(1 - (f_ZD / fJ)**2)
    
    # Plot the w_ZD point as an orange dot
    # Adding a label only to the first point so it doesn't repeat in the legend
    scatter_label = r'$\omega_{ZD}$' if i == 0 else None
    plt.scatter(f_ZD, y_ZD, color='orange', s=50, zorder=5, label=scatter_label)
    
    # Add a small text annotation next to the points
    plt.annotate(r'$\omega_{ZD}$', (f_ZD, y_ZD), textcoords="offset points", 
                 xytext=(5,5), ha='left', color='orange', fontsize=12)

# 5. Formatting the plot
plt.xlabel(r'$\omega_m / 2\pi$ (GHz)', fontsize=12)
plt.ylabel(r'$k_m a$', fontsize=12)
plt.title(r'Plot of $k_m a$ vs $\omega_m / 2\pi$', fontsize=14)

# Set axis limits
plt.xlim(0, 45)
# Limiting y-axis because the function approaches infinity as x approaches 0
plt.ylim(0, 1) 

plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

# Show the plot
plt.show()