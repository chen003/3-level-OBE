"""
Example with custom parameters and initial state preparation via Rabi oscillation.

This script demonstrates a three-level system where the initial state is prepared
by a detuned Rabi oscillation between levels 1 and 2, creating a coherent superposition.
"""

import numpy as np
import matplotlib.pyplot as plt
from three_level_obe import ThreeLevelOBE, SystemParameters


# Fixed parameters (defined before the function)
ALPHA1 = 1.0  # Hz
ALPHA2 = 0.108 * ALPHA1  # Hz
BETA = 0.0  # Hz (B coupling)
DELTA_H = 0.0  # Hz
GAMMA1 = 0.0  # Hz
GAMMA2 = 0.0  # Hz
GAMMA3 = 100.0  # Hz
GAMMA12 = 33.0  # Hz
GAMMA13 = GAMMA3 / 2  # Hz = 50
GAMMA23 = GAMMA3 / 2  # Hz = 50
OMEGA_21 = 10e5  # Hz = 1e6 Hz

# Rabi pulse parameters for initial state preparation
OMEGA_RABI = 0.5e3  # Hz = 500 Hz
TAU = np.pi / (2 * OMEGA_RABI)  # Duration of pi/2 pulse


def calculate_initial_state(detuning):
    """
    Calculate initial state from a detuned Rabi oscillation.

    Starting from state |1⟩, apply a detuned Rabi pulse with:
    - Rabi frequency: Omega = 500 Hz
    - Detuning: variable
    - Duration: tau = pi/(2*Omega)

    Args:
        detuning: Detuning of the Rabi pulse (Hz)

    Returns:
        Tuple of (rho_11, rho_22, rho_33, rho_12, rho_13, rho_23)
        Initial density matrix elements
    """
    Omega = OMEGA_RABI
    Delta = detuning
    tau = TAU

    # Effective Rabi frequency
    Omega_eff = np.sqrt(Omega**2 + Delta**2)

    # For a two-level system starting in |1⟩, after time tau:
    # The state is |psi⟩ = c_1|1⟩ + c_2|2⟩

    # Population transfer to level 2
    if Omega_eff > 1e-10:  # Avoid division by zero
        P_2 = (Omega / Omega_eff)**2 * np.sin(Omega_eff * tau / 2)**2
    else:
        P_2 = 0.0

    P_1 = 1.0 - P_2
    P_3 = 0.0  # Level 3 is not involved in initial preparation

    # Coherence rho_12 (in rotating frame)
    # For detuned Rabi oscillation: rho_12 = c_1* c_2
    # where c_1 and c_2 are the probability amplitudes

    # Probability amplitudes after the pulse
    c_1 = np.cos(Omega_eff * tau / 2) + 1j * (Delta / Omega_eff) * np.sin(Omega_eff * tau / 2)
    c_2 = -1j * (Omega / Omega_eff) * np.sin(Omega_eff * tau / 2)

    # Coherence (already in rotating frame since we just applied the pulse)
    rho_12 = np.conj(c_1) * c_2

    # Other coherences are zero (level 3 not involved)
    rho_13 = 0.0 + 0.0j
    rho_23 = 0.0 + 0.0j

    print(f"Initial state preparation (Detuning = {detuning:.2f} Hz):")
    print(f"  Effective Rabi frequency: {Omega_eff:.2f} Hz")
    print(f"  Pulse duration: {tau*1e3:.4f} ms")
    print(f"  Population P_1 = {P_1:.6f}")
    print(f"  Population P_2 = {P_2:.6f}")
    print(f"  Coherence |rho_12| = {np.abs(rho_12):.6f}")
    print(f"  Coherence phase = {np.angle(rho_12):.4f} rad")
    print()

    return P_1, P_2, P_3, rho_12, rho_13, rho_23


def run_three_level_dynamics(delta_E, detuning_prep=0.0, t_max=0.1, n_points=1000):
    """
    Run three-level OBE dynamics with specified parameters.

    Args:
        delta_E: Detuning for the 2-3 transition (Hz)
        detuning_prep: Detuning for initial state preparation (Hz)
        t_max: Maximum simulation time (seconds)
        n_points: Number of time points

    Returns:
        Dictionary with results from solve()
    """
    # Calculate initial state from Rabi pulse
    rho_11_init, rho_22_init, rho_33_init, rho_12_init, rho_13_init, rho_23_init = \
        calculate_initial_state(detuning_prep)

    # Set up system parameters
    params = SystemParameters(
        gamma_1=GAMMA1,
        gamma_2=GAMMA2,
        gamma_3=GAMMA3,
        gamma_12=GAMMA12,
        gamma_13=GAMMA13,
        gamma_23=GAMMA23,
        rho_11_0=1.0,  # Equilibrium (not used since we specify initial state)
        rho_22_0=0.0,
        rho_33_0=0.0,
        B=BETA + 0.0j,
        alpha_1=ALPHA1 + 0.0j,
        alpha_2=ALPHA2 + 0.0j,
        Delta_H=DELTA_H,
        Delta_E=delta_E,
        omega_H=OMEGA_21,  # Using omega_21 for omega_H
        omega_21=OMEGA_21
    )

    # Create initial state vector
    # State vector: [rho_11, rho_22, rho_33, Re(rho_12), Im(rho_12),
    #                Re(rho_13), Im(rho_13), Re(rho_23), Im(rho_23)]
    y0 = np.array([
        rho_11_init,
        rho_22_init,
        rho_33_init,
        np.real(rho_12_init),
        np.imag(rho_12_init),
        np.real(rho_13_init),
        np.imag(rho_13_init),
        np.real(rho_23_init),
        np.imag(rho_23_init)
    ])

    # Create solver and run
    solver = ThreeLevelOBE(params)
    t_eval = np.linspace(0, t_max, n_points)
    results = solver.solve((0, t_max), y0=y0, t_eval=t_eval)

    print(f"Simulation parameters:")
    print(f"  Delta_E = {delta_E:.2f} Hz")
    print(f"  Simulation time: {t_max*1e3:.2f} ms")
    print(f"  Time step: {(t_max/n_points)*1e6:.4f} µs")
    print()

    if results['solution'].success:
        print(f"Final state (t = {t_max*1e3:.2f} ms):")
        print(f"  rho_11 = {results['rho_11'][-1]:.6f}")
        print(f"  rho_22 = {results['rho_22'][-1]:.6f}")
        print(f"  rho_33 = {results['rho_33'][-1]:.6f}")
        print(f"  |rho_12| = {np.abs(results['rho_12_tilde'][-1]):.6e}")
        print(f"  |rho_13| = {np.abs(results['rho_13_tilde'][-1]):.6e}")
        print(f"  |rho_23| = {np.abs(results['rho_23_tilde'][-1]):.6e}")
    else:
        print(f"Warning: Solution failed - {results['solution'].message}")

    return results


def plot_results_custom(results, delta_E, detuning_prep):
    """Create custom plots for the results."""
    fig = plt.figure(figsize=(14, 10))

    # Convert time to milliseconds for plotting
    t_ms = results['t'] * 1e3

    # Populations
    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(t_ms, results['rho_11'], 'b-', label=r'$\rho_{11}$', linewidth=2)
    ax1.plot(t_ms, results['rho_22'], 'r-', label=r'$\rho_{22}$', linewidth=2)
    ax1.plot(t_ms, results['rho_33'], 'g-', label=r'$\rho_{33}$', linewidth=2)
    ax1.set_xlabel('Time (ms)', fontsize=11)
    ax1.set_ylabel('Population', fontsize=11)
    ax1.set_title('Populations', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Population in level 3 (zoomed)
    ax2 = plt.subplot(3, 2, 2)
    ax2.plot(t_ms, results['rho_33'], 'g-', linewidth=2)
    ax2.set_xlabel('Time (ms)', fontsize=11)
    ax2.set_ylabel(r'$\rho_{33}$', fontsize=11)
    ax2.set_title('Population in Level 3 (Detail)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Coherence rho_12
    ax3 = plt.subplot(3, 2, 3)
    ax3.plot(t_ms, np.abs(results['rho_12_tilde']), 'b-', linewidth=2)
    ax3.set_xlabel('Time (ms)', fontsize=11)
    ax3.set_ylabel(r'$|\tilde{\rho}_{12}|$', fontsize=11)
    ax3.set_title(r'$\tilde{\rho}_{12}$ Magnitude', fontsize=12)
    ax3.grid(True, alpha=0.3)

    # Coherence rho_13
    ax4 = plt.subplot(3, 2, 4)
    ax4.plot(t_ms, np.abs(results['rho_13_tilde']), 'r-', linewidth=2)
    ax4.set_xlabel('Time (ms)', fontsize=11)
    ax4.set_ylabel(r'$|\tilde{\rho}_{13}|$', fontsize=11)
    ax4.set_title(r'$\tilde{\rho}_{13}$ Magnitude', fontsize=12)
    ax4.grid(True, alpha=0.3)

    # Coherence rho_23
    ax5 = plt.subplot(3, 2, 5)
    ax5.plot(t_ms, np.abs(results['rho_23_tilde']), 'g-', linewidth=2)
    ax5.set_xlabel('Time (ms)', fontsize=11)
    ax5.set_ylabel(r'$|\tilde{\rho}_{23}|$', fontsize=11)
    ax5.set_title(r'$\tilde{\rho}_{23}$ Magnitude', fontsize=12)
    ax5.grid(True, alpha=0.3)

    # Population conservation check
    ax6 = plt.subplot(3, 2, 6)
    total_pop = results['rho_11'] + results['rho_22'] + results['rho_33']
    ax6.plot(t_ms, total_pop - 1, 'k-', linewidth=2)
    ax6.set_xlabel('Time (ms)', fontsize=11)
    ax6.set_ylabel('Deviation from 1', fontsize=11)
    ax6.set_title('Population Conservation', fontsize=12)
    ax6.grid(True, alpha=0.3)
    ax6.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    fig.suptitle(f'Three-Level Dynamics: $\Delta_E$ = {delta_E:.1f} Hz, '
                 f'Prep. Detuning = {detuning_prep:.1f} Hz',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    return fig


def example_single_run():
    """Example: Single run with specific parameters."""
    print("="*70)
    print("Example: Single Run with Custom Parameters")
    print("="*70)
    print()

    print(f"Fixed system parameters:")
    print(f"  α₁ = {ALPHA1} Hz")
    print(f"  α₂ = {ALPHA2} Hz")
    print(f"  β (B) = {BETA} Hz")
    print(f"  Δ_H = {DELTA_H} Hz")
    print(f"  γ₁ = {GAMMA1} Hz")
    print(f"  γ₂ = {GAMMA2} Hz")
    print(f"  γ₃ = {GAMMA3} Hz")
    print(f"  γ₁₂ = {GAMMA12} Hz")
    print(f"  γ₁₃ = {GAMMA13} Hz")
    print(f"  γ₂₃ = {GAMMA23} Hz")
    print(f"  ω₂₁ = {OMEGA_21:.2e} Hz")
    print()

    # Run with specific parameters
    delta_E = 0.0  # Resonant with level 3
    detuning_prep = 0.0  # Resonant preparation (pi/2 pulse)
    t_max = 0.05  # 50 ms

    results = run_three_level_dynamics(delta_E, detuning_prep, t_max, n_points=2000)

    # Plot
    fig = plot_results_custom(results, delta_E, detuning_prep)
    plt.savefig('custom_example_single.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved as: custom_example_single.png")
    plt.show()


def example_delta_E_scan():
    """Example: Scan over Delta_E values."""
    print("="*70)
    print("Example: Scan over Delta_E")
    print("="*70)
    print()

    # Scan parameters
    delta_E_values = np.linspace(-200, 200, 21)
    detuning_prep = 0.0  # Resonant preparation
    t_max = 0.05  # 50 ms

    max_rho_33_values = []
    final_rho_33_values = []

    print(f"Scanning Delta_E from {delta_E_values[0]:.1f} to {delta_E_values[-1]:.1f} Hz")
    print(f"Initial state: Resonant π/2 pulse (equal superposition)")
    print()

    for i, delta_E in enumerate(delta_E_values):
        print(f"[{i+1}/{len(delta_E_values)}] Delta_E = {delta_E:.1f} Hz...", end=' ')
        results = run_three_level_dynamics(delta_E, detuning_prep, t_max, n_points=1000)

        max_rho_33 = np.max(results['rho_33'])
        final_rho_33 = results['rho_33'][-1]

        max_rho_33_values.append(max_rho_33)
        final_rho_33_values.append(final_rho_33)

        print(f"max(ρ₃₃) = {max_rho_33:.6f}, final ρ₃₃ = {final_rho_33:.6f}")

    # Plot scan results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(delta_E_values, max_rho_33_values, 'o-', linewidth=2, markersize=6)
    ax1.set_xlabel(r'$\Delta_E$ (Hz)', fontsize=12)
    ax1.set_ylabel(r'max($\rho_{33}$)', fontsize=12)
    ax1.set_title('Maximum Population in Level 3', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    ax2.plot(delta_E_values, final_rho_33_values, 'o-', linewidth=2, markersize=6, color='green')
    ax2.set_xlabel(r'$\Delta_E$ (Hz)', fontsize=12)
    ax2.set_ylabel(r'$\rho_{33}(t_{final})$', fontsize=12)
    ax2.set_title(f'Final Population in Level 3 (t = {t_max*1e3:.0f} ms)', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('custom_example_deltaE_scan.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved as: custom_example_deltaE_scan.png")
    plt.show()


def example_detuning_prep_scan():
    """Example: Scan over initial preparation detuning."""
    print("="*70)
    print("Example: Scan over Preparation Detuning")
    print("="*70)
    print()

    # Scan parameters
    detuning_prep_values = np.linspace(-1000, 1000, 21)
    delta_E = 0.0  # Resonant with level 3
    t_max = 0.05  # 50 ms

    max_rho_33_values = []
    initial_rho_22_values = []

    print(f"Scanning preparation detuning from {detuning_prep_values[0]:.1f} to {detuning_prep_values[-1]:.1f} Hz")
    print(f"Delta_E = {delta_E:.1f} Hz (resonant)")
    print()

    for i, detuning_prep in enumerate(detuning_prep_values):
        print(f"[{i+1}/{len(detuning_prep_values)}] Detuning = {detuning_prep:.1f} Hz...", end=' ')
        results = run_three_level_dynamics(delta_E, detuning_prep, t_max, n_points=1000)

        initial_rho_22 = results['rho_22'][0]
        max_rho_33 = np.max(results['rho_33'])

        initial_rho_22_values.append(initial_rho_22)
        max_rho_33_values.append(max_rho_33)

        print(f"initial ρ₂₂ = {initial_rho_22:.6f}, max(ρ₃₃) = {max_rho_33:.6f}")

    # Plot scan results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(detuning_prep_values, initial_rho_22_values, 'o-', linewidth=2, markersize=6, color='red')
    ax1.set_xlabel('Preparation Detuning (Hz)', fontsize=12)
    ax1.set_ylabel(r'Initial $\rho_{22}$', fontsize=12)
    ax1.set_title('Initial Population Transfer (Rabi Pulse)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    ax2.plot(detuning_prep_values, max_rho_33_values, 'o-', linewidth=2, markersize=6, color='green')
    ax2.set_xlabel('Preparation Detuning (Hz)', fontsize=12)
    ax2.set_ylabel(r'max($\rho_{33}$)', fontsize=12)
    ax2.set_title('Maximum Population in Level 3', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('custom_example_prep_scan.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved as: custom_example_prep_scan.png")
    plt.show()


if __name__ == "__main__":
    import sys

    print("\n" + "="*70)
    print("Three-Level OBE with Custom Parameters")
    print("="*70)
    print()

    if len(sys.argv) > 1:
        example_choice = sys.argv[1]
    else:
        print("Available examples:")
        print("  1 - Single run with default parameters")
        print("  2 - Scan over Delta_E")
        print("  3 - Scan over preparation detuning")
        print("  all - Run all examples")
        print()
        example_choice = input("Enter example number (default: 1): ").strip() or "1"

    if example_choice == "1":
        example_single_run()
    elif example_choice == "2":
        example_delta_E_scan()
    elif example_choice == "3":
        example_detuning_prep_scan()
    elif example_choice == "all":
        example_single_run()
        example_delta_E_scan()
        example_detuning_prep_scan()
    else:
        print(f"Unknown example: {example_choice}")
        print("Available: 1, 2, 3, all")
