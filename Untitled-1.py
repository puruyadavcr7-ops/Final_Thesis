"""
Linear ABCD analysis of a Left-Handed Josephson Transmission Line (LH-JTL).

Reference
---------
Kow, Podolskiy, Kamal,
"Self phase-matched broadband amplification with a left-handed Josephson
transmission line," arXiv:2201.04660v2 (2024).

Unit cell (Fig 1a):
    series MIM capacitor C  →  shunt (L_J || C_J || C_g) to ground

The Josephson junction is modeled here as its LINEARIZED inductance L_J.
The cubic Josephson nonlinearity responsible for parametric amplification
is NOT captured by ABCD analysis — this script studies the linear
foundation only (dispersion, passband, parasitic loading at scale).
For actual gain, use Harmonic Balance in ADS with a true nonlinear JJ.

Purpose
-------
Answer the parasitic-loading question at chain scale:
    Does an extracted cell-to-ground parasitic capacitance C_g
    meaningfully alter the linear dispersion of the chain as N grows?

We sweep N ∈ {10, 50, 100, 500} and compare ideal vs. parasitic-loaded
cells. The headline metric is cumulative phase error Δϕ = (k_paras − k_ideal)·N·a
at the pump frequency — if it exceeds ~π/4 across the chain, parasitics
break the phase-matching condition Δk_L + Δk_NL = 0 (Eqs. 7a–7b of the paper).

Architecture
------------
* CellParams       — dataclass, single source of truth for circuit values
* unit_cell_abcd   — pure function, (omega, params) → batched ABCD
* cascade_n        — pure function, T^N via eigendecomposition
* abcd_to_s21_s11  — pure function, ABCD → S-parameters
* bloch_dispersion — pure function, Tr(T)/2 → k(ω) per cell
* run_parasitic_sweep, print_summary, sanity_check — orchestration
* main             — entry point

Run:
    python lhjtl_linear_sweep.py
Outputs:
    lhjtl_parasitic_sweep.png + console summary table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt


# ─── Constants ──────────────────────────────────────────────────────────────
Z0 = 50.0  # Ω, reference impedance for S-parameter extraction


# ─── Cell parameters ────────────────────────────────────────────────────────
@dataclass
class CellParams:
    """LH-JTL unit cell parameters (Kow et al. 2022, Fig 2(b) values)."""
    L_J: float = 1670e-12       # H, linearized Josephson inductance
    C_J: float = 9.6e-15        # F, intrinsic JJ shunt capacitance
    C:   float = 663e-15        # F, series MIM capacitor (your extracted value)
    C_g: float = 0.0            # F, cell-to-ground parasitic (per study)
    a:   float = 10e-6          # m, unit cell length

    @property
    def Z_c(self) -> float:
        """Characteristic impedance √(L_J / C). Should land near 50 Ω by design."""
        return float(np.sqrt(self.L_J / self.C))

    @property
    def f_J_GHz(self) -> float:
        """Josephson plasma cutoff f_J = 1 / (2π·√(L_J·C_J))."""
        return float(1.0 / (2 * np.pi * np.sqrt(self.L_J * self.C_J)) / 1e9)


# ─── Physics: pure functions ────────────────────────────────────────────────
def unit_cell_abcd(omega: np.ndarray, p: CellParams) -> np.ndarray:
    """
    ABCD matrix per unit cell, broadcast over frequency.

    Topology (Fig 1a, read left to right):
        series Z_s = 1/(jωC)
        shunt  Y_p = 1/(jωL_J) + jω·(C_J + C_g)

    The parasitic is lumped at the shunt node in this simple model.
    For a Π split (C_g/2 on each side of the series cap), modify here.

    Parameters
    ----------
    omega : (n_freq,) ndarray, rad/s
    p     : CellParams

    Returns
    -------
    T : (n_freq, 2, 2) complex ndarray
    """
    jw = 1j * omega
    Z_s = 1.0 / (jw * p.C)
    Y_p = 1.0 / (jw * p.L_J) + jw * (p.C_J + p.C_g)

    n = omega.size
    T_series = np.zeros((n, 2, 2), dtype=complex)
    T_series[:, 0, 0] = 1.0
    T_series[:, 0, 1] = Z_s
    T_series[:, 1, 1] = 1.0

    T_shunt = np.zeros((n, 2, 2), dtype=complex)
    T_shunt[:, 0, 0] = 1.0
    T_shunt[:, 1, 0] = Y_p
    T_shunt[:, 1, 1] = 1.0

    # Batched matmul: numpy broadcasts the leading (n_freq,) dim
    return T_series @ T_shunt


def cascade_n(T_cell: np.ndarray, N: int) -> np.ndarray:
    """
    Compute T_cell^N per frequency via eigendecomposition.

    For a passive reciprocal 2×2 matrix det(T)=1, so eigenvalues are 1/each-other.
    In the stopband, one |λ|>1 grows exponentially under N — overflow warnings
    here are benign because the final |S21| → 0 there regardless.
    """
    eigvals, eigvecs = np.linalg.eig(T_cell)
    with np.errstate(over='ignore', invalid='ignore'):
        eigvals_N = eigvals ** N
        D_N = np.zeros_like(T_cell)
        D_N[:, 0, 0] = eigvals_N[:, 0]
        D_N[:, 1, 1] = eigvals_N[:, 1]
        return eigvecs @ D_N @ np.linalg.inv(eigvecs)


def abcd_to_s21_s11(T: np.ndarray, Z0: float = Z0) -> tuple[np.ndarray, np.ndarray]:
    """Convert ABCD → (S11, S21) at reference impedance Z0."""
    A, B, C, D = T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        denom = A + B / Z0 + C * Z0 + D
        S11 = (A + B / Z0 - C * Z0 - D) / denom
        S21 = 2.0 / denom
    return S11, S21


def bloch_dispersion(T_cell: np.ndarray, a: float) -> np.ndarray:
    """
    Bloch-Floquet dispersion: cos(k·a) = (A + D) / 2.

    Returns k(ω) [rad/m]. Numerically much cleaner than phase-unwrapping
    a long S21, because Bloch operates on the single-cell matrix.
    """
    cos_ka = (T_cell[:, 0, 0] + T_cell[:, 1, 1]) / 2.0
    # arccos handles |arg|>1 (stopband) by returning a complex value;
    # the real part is the propagating-wave k(ω).
    return np.real(np.arccos(cos_ka)) / a


# ─── Orchestration ──────────────────────────────────────────────────────────
def run_parasitic_sweep(
    N_list: list[int],
    freq_GHz: np.ndarray,
    p_ideal: CellParams,
    p_paras: CellParams,
    out_png: str = 'lhjtl_parasitic_sweep.png',
    pump_GHz: float = 7.5,
) -> list[dict]:
    """Run the ideal-vs-parasitic comparison across N and plot."""
    omega = 2 * np.pi * freq_GHz * 1e9

    T_cell_ideal = unit_cell_abcd(omega, p_ideal)
    T_cell_paras = unit_cell_abcd(omega, p_paras)

    k_ideal = bloch_dispersion(T_cell_ideal, p_ideal.a)
    k_paras = bloch_dispersion(T_cell_paras, p_paras.a)

    fig, axes = plt.subplots(
        len(N_list), 2,
        figsize=(13, 3.0 * len(N_list)),
        sharex='col',
    )

    summary: list[dict] = []
    idx_pump = int(np.argmin(np.abs(freq_GHz - pump_GHz)))

    for i, N in enumerate(N_list):
        T_N_ideal = cascade_n(T_cell_ideal, N)
        T_N_paras = cascade_n(T_cell_paras, N)
        _, S21_i = abcd_to_s21_s11(T_N_ideal)
        _, S21_p = abcd_to_s21_s11(T_N_paras)

        # --- column 1: |S21| dB
        with np.errstate(divide='ignore'):
            mag_i = 20 * np.log10(np.abs(S21_i))
            mag_p = 20 * np.log10(np.abs(S21_p))

        ax = axes[i, 0]
        ax.plot(freq_GHz, mag_i, label='ideal (no parasitic)', lw=1.4)
        ax.plot(freq_GHz, mag_p, '--',
                label=f'with C_g = {p_paras.C_g*1e15:.2f} fF', lw=1.4)
        ax.set_ylabel('|S21| (dB)')
        ax.set_title(f'N = {N} cells')
        ax.set_ylim(-80, 5)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc='lower left', fontsize=9)

        # --- column 2: cumulative phase error across the chain
        cum_phase_err = (k_paras - k_ideal) * N * p_ideal.a   # radians
        ax2 = axes[i, 1]
        ax2.plot(freq_GHz, cum_phase_err / np.pi, color='crimson', lw=1.4)
        ax2.axhline(0.25, color='gray', linestyle=':', alpha=0.7,
                    label='±π/4 phase-matching threshold')
        ax2.axhline(-0.25, color='gray', linestyle=':', alpha=0.7)
        ax2.set_ylabel('Cumulative Δϕ / π')
        ax2.grid(True, alpha=0.3)
        if i == 0:
            ax2.legend(loc='upper left', fontsize=9)

        summary.append({
            'N': N,
            'S21_ideal_dB': float(mag_i[idx_pump]),
            'S21_paras_dB': float(mag_p[idx_pump]),
            'cum_dphi_over_pi': float(cum_phase_err[idx_pump] / np.pi),
        })

    axes[-1, 0].set_xlabel('Frequency (GHz)')
    axes[-1, 1].set_xlabel('Frequency (GHz)')
    fig.suptitle(
        f'LH-JTL linear sweep — parasitic effect vs chain length\n'
        f'L_J = {p_ideal.L_J*1e12:.0f} pH,  '
        f'C_J = {p_ideal.C_J*1e15:.1f} fF,  '
        f'C = {p_ideal.C*1e15:.0f} fF,  '
        f'Z_c ≈ {p_ideal.Z_c:.1f} Ω,  '
        f'f_J ≈ {p_ideal.f_J_GHz:.1f} GHz',
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    return summary


def print_summary(rows: list[dict], pump_GHz: float = 7.5) -> None:
    print(f'\n─── Summary at pump frequency {pump_GHz} GHz ───')
    print(f'{"N":>5} | {"|S21|_ideal (dB)":>18} | {"|S21|_paras (dB)":>18} | '
          f'{"cum Δϕ/π":>10}')
    print('-' * 70)
    for r in rows:
        print(f'{r["N"]:>5} | '
              f'{r["S21_ideal_dB"]:>18.3f} | '
              f'{r["S21_paras_dB"]:>18.3f} | '
              f'{r["cum_dphi_over_pi"]:>10.4f}')
    print()


def sanity_check(p: CellParams) -> None:
    """Quick consistency check against analytical predictions."""
    print('─── Sanity check ───')
    print(f'Z_c = √(L_J/C)    = {p.Z_c:.2f} Ω   (target ≈ 50 Ω)')
    print(f'f_J = 1/(2π√L_JC_J) = {p.f_J_GHz:.2f} GHz (paper: 39.7 GHz for Fig 2 params)')


# ─── Entry point ────────────────────────────────────────────────────────────
def main() -> None:
    # ──── EDIT HERE: replace C_g with your COMSOL-extracted value ───────
    p_ideal = CellParams(C_g=0.0)
    p_paras = CellParams(C_g=6.77e-15)   # placeholder: 5 fF, ~50% of C_J
    # ────────────────────────────────────────────────────────────────────

    sanity_check(p_ideal)

    freq_GHz = np.linspace(1.0, 12.0, 2001)
    N_list = [10, 50, 100, 500]

    rows = run_parasitic_sweep(
        N_list=N_list,
        freq_GHz=freq_GHz,
        p_ideal=p_ideal,
        p_paras=p_paras,
        out_png='lhjtl_parasitic_sweep.png',
        pump_GHz=7.5,
    )
    print_summary(rows, pump_GHz=7.5)
    plt.show()


if __name__ == '__main__':
    main()