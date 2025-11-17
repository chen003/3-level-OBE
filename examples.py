"""
Example scripts for using the three-level optical Bloch equations solver.

This file contains several examples demonstrating different physical scenarios.
"""

import numpy as np
import matplotlib.pyplot as plt
from three_level_obe import ThreeLevelOBE, SystemParameters


def example_1_basic():
    """
    Example 1: Basic three-level system with moderate coupling.

    This example shows a simple case with equal relaxation rates and
    moderate coupling strengths.
    """
    print("\n" + "="*60)
    print("Example 1: Basic Three-Level System")
    print("="*60)

    params = SystemParameters(
        gamma_1=0.1,
        gamma_2=0.1,
        gamma_3=0.1,
        gamma_12=0.05,
        gamma_13=0.05,
        gamma_23=0.05,
        rho_11_0=1.0,
        rho_22_0=0.0,
        rho_33_0=0.0,
        B=0.5 + 0.0j,  # Moderate coupling for numerical stability
        alpha_1=0.3 + 0.0j,
        alpha_2=0.3 + 0.0j,
        Delta_H=0.0,
        Delta_E=0.0,
        omega_H=5.0,
        omega_21=5.0
    )

    solver = ThreeLevelOBE(params)
    t_eval = np.linspace(0, 50, 1000)
    results = solver.solve((0, 50), t_eval=t_eval)

    print(f"Final populations:")
    print(f"  rho_11 = {results['rho_11'][-1]:.4f}")
    print(f"  rho_22 = {results['rho_22'][-1]:.4f}")
    print(f"  rho_33 = {results['rho_33'][-1]:.4f}")
    print(f"  Total  = {results['rho_11'][-1] + results['rho_22'][-1] + results['rho_33'][-1]:.6f}")

    solver.plot_all(results)
    plt.savefig('example_1_basic.png', dpi=150, bbox_inches='tight')
    print("Plot saved as: example_1_basic.png")


def example_2_resonant_driving():
    """
    Example 2: Resonant two-photon transition.

    This example demonstrates resonant driving where Delta_H = Delta_E = 0,
    allowing efficient population transfer to the third level.
    """
    print("\n" + "="*60)
    print("Example 2: Resonant Two-Photon Transition")
    print("="*60)

    params = SystemParameters(
        gamma_1=0.01,
        gamma_2=0.01,
        gamma_3=0.01,
        gamma_12=0.005,
        gamma_13=0.005,
        gamma_23=0.005,
        rho_11_0=1.0,
        rho_22_0=0.0,
        rho_33_0=0.0,
        B=1.0 + 0.0j,
        alpha_1=1.0 + 0.0j,
        alpha_2=1.0 + 0.0j,
        Delta_H=0.0,
        Delta_E=0.0,
        omega_H=10.0,
        omega_21=10.0
    )

    solver = ThreeLevelOBE(params)
    t_eval = np.linspace(0, 100, 2000)
    results = solver.solve((0, 100), t_eval=t_eval)

    print(f"Final populations:")
    print(f"  rho_11 = {results['rho_11'][-1]:.4f}")
    print(f"  rho_22 = {results['rho_22'][-1]:.4f}")
    print(f"  rho_33 = {results['rho_33'][-1]:.4f}")

    # Find maximum population in level 3
    max_rho_33 = np.max(results['rho_33'])
    t_max = results['t'][np.argmax(results['rho_33'])]
    print(f"  Max rho_33 = {max_rho_33:.4f} at t = {t_max:.2f}")

    solver.plot_all(results)
    plt.savefig('example_2_resonant.png', dpi=150, bbox_inches='tight')
    print("Plot saved as: example_2_resonant.png")


def example_3_detuned():
    """
    Example 3: Detuned system.

    This example shows the effect of detuning on population dynamics.
    """
    print("\n" + "="*60)
    print("Example 3: Detuned System")
    print("="*60)

    params = SystemParameters(
        gamma_1=0.1,
        gamma_2=0.1,
        gamma_3=0.1,
        gamma_12=0.05,
        gamma_13=0.05,
        gamma_23=0.05,
        rho_11_0=1.0,
        rho_22_0=0.0,
        rho_33_0=0.0,
        B=0.5 + 0.0j,
        alpha_1=0.3 + 0.0j,
        alpha_2=0.3 + 0.0j,
        Delta_H=2.0,  # Detuned from 1-2 resonance
        Delta_E=-1.0,  # Detuned from 2-3 resonance
        omega_H=5.0,
        omega_21=5.0
    )

    solver = ThreeLevelOBE(params)
    t_eval = np.linspace(0, 50, 1000)
    results = solver.solve((0, 50), t_eval=t_eval)

    print(f"Final populations:")
    print(f"  rho_11 = {results['rho_11'][-1]:.4f}")
    print(f"  rho_22 = {results['rho_22'][-1]:.4f}")
    print(f"  rho_33 = {results['rho_33'][-1]:.4f}")

    solver.plot_all(results)
    plt.savefig('example_3_detuned.png', dpi=150, bbox_inches='tight')
    print("Plot saved as: example_3_detuned.png")


def example_4_rabi_oscillations():
    """
    Example 4: Rabi oscillations in weak damping limit.

    This example uses very weak damping to observe coherent Rabi oscillations.
    """
    print("\n" + "="*60)
    print("Example 4: Rabi Oscillations (Weak Damping)")
    print("="*60)

    params = SystemParameters(
        gamma_1=0.001,
        gamma_2=0.001,
        gamma_3=0.001,
        gamma_12=0.0005,
        gamma_13=0.0005,
        gamma_23=0.0005,
        rho_11_0=1.0,
        rho_22_0=0.0,
        rho_33_0=0.0,
        B=0.5 + 0.0j,
        alpha_1=0.3 + 0.0j,
        alpha_2=0.3 + 0.0j,
        Delta_H=0.0,
        Delta_E=0.0,
        omega_H=1.0,
        omega_21=1.0
    )

    solver = ThreeLevelOBE(params)
    t_eval = np.linspace(0, 200, 4000)
    results = solver.solve((0, 200), t_eval=t_eval)

    print(f"Final populations:")
    print(f"  rho_11 = {results['rho_11'][-1]:.4f}")
    print(f"  rho_22 = {results['rho_22'][-1]:.4f}")
    print(f"  rho_33 = {results['rho_33'][-1]:.4f}")

    # Estimate Rabi frequency from oscillations
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(results['rho_33'], height=0.01)
    if len(peaks) > 1:
        avg_period = np.mean(np.diff(results['t'][peaks]))
        rabi_freq = 2 * np.pi / avg_period
        print(f"  Estimated Rabi frequency: {rabi_freq:.4f}")

    solver.plot_all(results)
    plt.savefig('example_4_rabi.png', dpi=150, bbox_inches='tight')
    print("Plot saved as: example_4_rabi.png")


def example_5_parameter_scan():
    """
    Example 5: Parameter scan - effect of coupling strength.

    This example scans over different values of the coupling strength B
    to see how it affects the steady-state population distribution.
    """
    print("\n" + "="*60)
    print("Example 5: Parameter Scan (Coupling Strength)")
    print("="*60)

    B_values = np.linspace(0.1, 5.0, 20)
    final_populations = {'rho_11': [], 'rho_22': [], 'rho_33': []}

    for B in B_values:
        params = SystemParameters(
            gamma_1=0.1,
            gamma_2=0.1,
            gamma_3=0.1,
            gamma_12=0.05,
            gamma_13=0.05,
            gamma_23=0.05,
            rho_11_0=1.0,
            rho_22_0=0.0,
            rho_33_0=0.0,
            B=B + 0.0j,
            alpha_1=1.0 + 0.0j,
            alpha_2=1.0 + 0.0j,
            Delta_H=0.0,
            Delta_E=0.0,
            omega_H=5.0,
            omega_21=5.0
        )

        solver = ThreeLevelOBE(params)
        results = solver.solve((0, 100))

        final_populations['rho_11'].append(results['rho_11'][-1])
        final_populations['rho_22'].append(results['rho_22'][-1])
        final_populations['rho_33'].append(results['rho_33'][-1])

    # Plot parameter scan results
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(B_values, final_populations['rho_11'], 'b-o', label=r'$\rho_{11}$', linewidth=2)
    ax.plot(B_values, final_populations['rho_22'], 'r-s', label=r'$\rho_{22}$', linewidth=2)
    ax.plot(B_values, final_populations['rho_33'], 'g-^', label=r'$\rho_{33}$', linewidth=2)
    ax.set_xlabel('Coupling Strength |B|', fontsize=12)
    ax.set_ylabel('Steady-State Population', fontsize=12)
    ax.set_title('Effect of Coupling Strength on Steady-State Populations', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('example_5_parameter_scan.png', dpi=150, bbox_inches='tight')
    print("Plot saved as: example_5_parameter_scan.png")
    plt.show()

    print(f"\nAt B = {B_values[0]:.2f}:")
    print(f"  rho_11 = {final_populations['rho_11'][0]:.4f}")
    print(f"  rho_33 = {final_populations['rho_33'][0]:.4f}")
    print(f"At B = {B_values[-1]:.2f}:")
    print(f"  rho_11 = {final_populations['rho_11'][-1]:.4f}")
    print(f"  rho_33 = {final_populations['rho_33'][-1]:.4f}")


def run_all_examples():
    """Run all examples sequentially."""
    examples = [
        example_1_basic,
        example_2_resonant_driving,
        example_3_detuned,
        example_4_rabi_oscillations,
        example_5_parameter_scan
    ]

    for example in examples:
        try:
            example()
        except Exception as e:
            print(f"Error in {example.__name__}: {e}")

    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Run specific example
        example_map = {
            '1': example_1_basic,
            '2': example_2_resonant_driving,
            '3': example_3_detuned,
            '4': example_4_rabi_oscillations,
            '5': example_5_parameter_scan,
            'all': run_all_examples
        }

        example_num = sys.argv[1]
        if example_num in example_map:
            example_map[example_num]()
        else:
            print(f"Unknown example: {example_num}")
            print("Available examples: 1, 2, 3, 4, 5, all")
    else:
        # Run all examples by default
        run_all_examples()
