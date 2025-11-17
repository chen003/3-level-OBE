"""
Three-Level Optical Bloch Equations Solver

This module solves the optical Bloch equations for a three-level quantum system
with two driving fields and relaxation/dephasing processes.
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SystemParameters:
    """Parameters for the three-level optical Bloch equations.

    Attributes:
        gamma_1, gamma_2, gamma_3: Population relaxation rates for levels 1, 2, 3
        gamma_12, gamma_13, gamma_23: Dephasing rates for coherences
        rho_11_0, rho_22_0, rho_33_0: Equilibrium populations (should sum to 1)
        B: Complex coupling strength for 1-2 transition
        alpha_1: Complex coupling strength for 1-3 transition
        alpha_2: Complex coupling strength for 2-3 transition
        Delta_H: Detuning for the 1-2 transition
        Delta_E: Detuning for the 2-3 transition
        omega_H: Frequency of the rotating frame for 1-2 transition
        omega_21: Frequency difference between levels 2 and 1
    """
    # Relaxation rates
    gamma_1: float = 0.1
    gamma_2: float = 0.1
    gamma_3: float = 0.1

    # Dephasing rates
    gamma_12: float = 0.05
    gamma_13: float = 0.05
    gamma_23: float = 0.05

    # Equilibrium populations
    rho_11_0: float = 1.0
    rho_22_0: float = 0.0
    rho_33_0: float = 0.0

    # Coupling strengths (complex)
    B: complex = 1.0 + 0.0j
    alpha_1: complex = 0.5 + 0.0j
    alpha_2: complex = 0.5 + 0.0j

    # Detunings and frequencies
    Delta_H: float = 0.0
    Delta_E: float = 0.0
    omega_H: float = 1.0
    omega_21: float = 1.0

    def __post_init__(self):
        """Validate that equilibrium populations sum to 1."""
        total_pop = self.rho_11_0 + self.rho_22_0 + self.rho_33_0
        if not np.isclose(total_pop, 1.0):
            print(f"Warning: Equilibrium populations sum to {total_pop}, not 1.0")


class ThreeLevelOBE:
    """Solver for three-level optical Bloch equations."""

    def __init__(self, params: SystemParameters):
        """
        Initialize the solver with system parameters.

        Args:
            params: SystemParameters object containing all physical parameters
        """
        self.params = params

    def ode_system(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Define the system of ODEs for the three-level Bloch equations.

        The state vector y contains:
        [rho_11, rho_22, rho_33, Re(rho_12_tilde), Im(rho_12_tilde),
         Re(rho_13_tilde), Im(rho_13_tilde), Re(rho_23_tilde), Im(rho_23_tilde)]

        Args:
            t: Time
            y: State vector (9 real components)

        Returns:
            dy/dt: Time derivatives
        """
        p = self.params

        # Unpack state vector
        rho_11 = y[0]
        rho_22 = y[1]
        rho_33 = y[2]
        rho_12_tilde = y[3] + 1j*y[4]
        rho_13_tilde = y[5] + 1j*y[6]
        rho_23_tilde = y[7] + 1j*y[8]

        # Compute conjugates
        rho_21_tilde = np.conj(rho_12_tilde)
        rho_31_tilde = np.conj(rho_13_tilde)
        rho_32_tilde = np.conj(rho_23_tilde)

        # Time-dependent phase factors
        exp_iwHt = np.exp(1j * p.omega_H * t)
        exp_minus_iwHt = np.exp(-1j * p.omega_H * t)

        # Equation for rho_11
        # dot{rho}_11 = -gamma_1(rho_11 - rho_11^0) + (i*B_tilde*rho_21_tilde + i*alpha_1*rho_31_tilde + c.c.)
        drho_11_dt = (-p.gamma_1 * (rho_11 - p.rho_11_0) +
                      2 * np.real(1j * p.B * rho_21_tilde + 1j * p.alpha_1 * rho_31_tilde))

        # Equation for rho_22
        # dot{rho}_22 = -gamma_2(rho_22 - rho_22^0) + (i*B^**rho_12_tilde + i*alpha_2*rho_32_tilde + c.c.)
        drho_22_dt = (-p.gamma_2 * (rho_22 - p.rho_22_0) +
                      2 * np.real(1j * np.conj(p.B) * rho_12_tilde + 1j * p.alpha_2 * rho_32_tilde))

        # Equation for rho_33
        # dot{rho}_33 = -gamma_3(rho_33 - rho_33^0) + (i*alpha_1^**rho_13_tilde + i*alpha_2^**rho_23_tilde + c.c.)
        drho_33_dt = (-p.gamma_3 * (rho_33 - p.rho_33_0) +
                      2 * np.real(1j * np.conj(p.alpha_1) * rho_13_tilde + 1j * np.conj(p.alpha_2) * rho_23_tilde))

        # Equation for rho_12_tilde
        # dot{rho}_12_tilde = (i*Delta_H - gamma_12)*rho_12_tilde + i*B*(rho_22 - rho_11) +
        #                      (i*alpha_1*rho_32_tilde - i*alpha_2^**rho_13_tilde)*exp(-i*omega_H*t)
        drho_12_tilde_dt = ((1j * p.Delta_H - p.gamma_12) * rho_12_tilde +
                            1j * p.B * (rho_22 - rho_11) +
                            (1j * p.alpha_1 * rho_32_tilde - 1j * np.conj(p.alpha_2) * rho_13_tilde) * exp_minus_iwHt)

        # Equation for rho_13_tilde
        # dot{rho}_13_tilde = [i*(Delta_E + omega_21) - gamma_13]*rho_13_tilde + i*alpha_1*(rho_33 - rho_11) -
        #                      i*alpha_2^**rho_12_tilde*exp(i*omega_H*t) + i*(B*exp(i*omega_H*t) + c.c.)*rho_23_tilde
        drho_13_tilde_dt = ((1j * (p.Delta_E + p.omega_21) - p.gamma_13) * rho_13_tilde +
                            1j * p.alpha_1 * (rho_33 - rho_11) -
                            1j * np.conj(p.alpha_2) * rho_12_tilde * exp_iwHt +
                            1j * (p.B * exp_iwHt + np.conj(p.B) * exp_minus_iwHt) * rho_23_tilde)

        # Equation for rho_23_tilde
        # dot{rho}_23_tilde = (i*Delta_E - gamma_23)*rho_23_tilde + i*alpha_2*(rho_33 - rho_22) -
        #                      i*alpha_1^**rho_21_tilde*exp(-i*omega_H*t) + i*(B*exp(i*omega_H*t) + c.c.)*rho_13_tilde
        drho_23_tilde_dt = ((1j * p.Delta_E - p.gamma_23) * rho_23_tilde +
                            1j * p.alpha_2 * (rho_33 - rho_22) -
                            1j * np.conj(p.alpha_1) * rho_21_tilde * exp_minus_iwHt +
                            1j * (p.B * exp_iwHt + np.conj(p.B) * exp_minus_iwHt) * rho_13_tilde)

        # Pack derivatives into output vector
        dy = np.zeros(9, dtype=float)
        dy[0] = drho_11_dt
        dy[1] = drho_22_dt
        dy[2] = drho_33_dt
        dy[3] = np.real(drho_12_tilde_dt)
        dy[4] = np.imag(drho_12_tilde_dt)
        dy[5] = np.real(drho_13_tilde_dt)
        dy[6] = np.imag(drho_13_tilde_dt)
        dy[7] = np.real(drho_23_tilde_dt)
        dy[8] = np.imag(drho_23_tilde_dt)

        return dy

    def solve(self,
              t_span: Tuple[float, float],
              y0: Optional[np.ndarray] = None,
              t_eval: Optional[np.ndarray] = None,
              method: str = 'RK45',
              **kwargs) -> Dict:
        """
        Solve the three-level optical Bloch equations.

        Args:
            t_span: Tuple (t_start, t_end) for integration
            y0: Initial state vector. If None, defaults to equilibrium populations
                with zero coherences
            t_eval: Times at which to store solution. If None, solver chooses times
            method: Integration method (default: 'RK45')
            **kwargs: Additional arguments passed to solve_ivp

        Returns:
            Dictionary containing:
                - 't': time points
                - 'rho_11', 'rho_22', 'rho_33': populations
                - 'rho_12_tilde', 'rho_13_tilde', 'rho_23_tilde': coherences (complex)
                - 'solution': raw solution object from solve_ivp
        """
        # Set initial conditions if not provided
        if y0 is None:
            y0 = np.zeros(9, dtype=float)
            y0[0] = self.params.rho_11_0  # rho_11
            y0[1] = self.params.rho_22_0  # rho_22
            y0[2] = self.params.rho_33_0  # rho_33
            # Coherences start at zero

        # Set default tolerances if not provided
        if 'rtol' not in kwargs:
            kwargs['rtol'] = 1e-9
        if 'atol' not in kwargs:
            kwargs['atol'] = 1e-11

        # Solve the system
        solution = solve_ivp(
            self.ode_system,
            t_span,
            y0,
            method=method,
            t_eval=t_eval,
            **kwargs
        )

        # Extract and organize results
        results = {
            't': solution.t,
            'rho_11': solution.y[0],
            'rho_22': solution.y[1],
            'rho_33': solution.y[2],
            'rho_12_tilde': solution.y[3] + 1j * solution.y[4],
            'rho_13_tilde': solution.y[5] + 1j * solution.y[6],
            'rho_23_tilde': solution.y[7] + 1j * solution.y[8],
            'solution': solution
        }

        return results

    @staticmethod
    def plot_populations(results: Dict, figsize: Tuple[float, float] = (10, 6)):
        """
        Plot the populations as a function of time.

        Args:
            results: Dictionary returned by solve()
            figsize: Figure size (width, height)
        """
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(results['t'], results['rho_11'], 'b-', label=r'$\rho_{11}$ (Level 1)', linewidth=2)
        ax.plot(results['t'], results['rho_22'], 'r-', label=r'$\rho_{22}$ (Level 2)', linewidth=2)
        ax.plot(results['t'], results['rho_33'], 'g-', label=r'$\rho_{33}$ (Level 3)', linewidth=2)

        # Check population conservation
        total_pop = results['rho_11'] + results['rho_22'] + results['rho_33']
        ax.plot(results['t'], total_pop, 'k--', label='Total (should be 1)', linewidth=1, alpha=0.5)

        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Population', fontsize=12)
        ax.set_title('Three-Level System Populations', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig, ax

    @staticmethod
    def plot_coherences(results: Dict, figsize: Tuple[float, float] = (12, 8)):
        """
        Plot the coherences (magnitude and phase) as a function of time.

        Args:
            results: Dictionary returned by solve()
            figsize: Figure size (width, height)
        """
        fig, axes = plt.subplots(2, 3, figsize=figsize)

        coherences = [
            ('rho_12_tilde', r'$\tilde{\rho}_{12}$', 'blue'),
            ('rho_13_tilde', r'$\tilde{\rho}_{13}$', 'red'),
            ('rho_23_tilde', r'$\tilde{\rho}_{23}$', 'green')
        ]

        for i, (key, label, color) in enumerate(coherences):
            rho = results[key]

            # Magnitude
            axes[0, i].plot(results['t'], np.abs(rho), color=color, linewidth=2)
            axes[0, i].set_ylabel('Magnitude', fontsize=10)
            axes[0, i].set_title(f'{label} Magnitude', fontsize=11)
            axes[0, i].grid(True, alpha=0.3)

            # Phase
            axes[1, i].plot(results['t'], np.angle(rho), color=color, linewidth=2)
            axes[1, i].set_xlabel('Time', fontsize=10)
            axes[1, i].set_ylabel('Phase (rad)', fontsize=10)
            axes[1, i].set_title(f'{label} Phase', fontsize=11)
            axes[1, i].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig, axes

    @staticmethod
    def plot_all(results: Dict, figsize: Tuple[float, float] = (14, 10)):
        """
        Create a comprehensive plot with populations and coherences.

        Args:
            results: Dictionary returned by solve()
            figsize: Figure size (width, height)
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Populations (top row, spanning 2 columns)
        ax_pop = fig.add_subplot(gs[0, :2])
        ax_pop.plot(results['t'], results['rho_11'], 'b-', label=r'$\rho_{11}$', linewidth=2)
        ax_pop.plot(results['t'], results['rho_22'], 'r-', label=r'$\rho_{22}$', linewidth=2)
        ax_pop.plot(results['t'], results['rho_33'], 'g-', label=r'$\rho_{33}$', linewidth=2)
        ax_pop.set_ylabel('Population', fontsize=11)
        ax_pop.set_title('Populations', fontsize=12, fontweight='bold')
        ax_pop.legend(fontsize=9)
        ax_pop.grid(True, alpha=0.3)

        # Total population check (top right)
        ax_total = fig.add_subplot(gs[0, 2])
        total_pop = results['rho_11'] + results['rho_22'] + results['rho_33']
        ax_total.plot(results['t'], total_pop - 1, 'k-', linewidth=2)
        ax_total.set_ylabel('Deviation from 1', fontsize=10)
        ax_total.set_title('Population Conservation', fontsize=11)
        ax_total.grid(True, alpha=0.3)
        ax_total.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))

        # Coherence magnitudes (middle row)
        coherences = [
            ('rho_12_tilde', r'$|\tilde{\rho}_{12}|$', 'blue', 0),
            ('rho_13_tilde', r'$|\tilde{\rho}_{13}|$', 'red', 1),
            ('rho_23_tilde', r'$|\tilde{\rho}_{23}|$', 'green', 2)
        ]

        for key, label, color, idx in coherences:
            ax = fig.add_subplot(gs[1, idx])
            ax.plot(results['t'], np.abs(results[key]), color=color, linewidth=2)
            ax.set_ylabel('Magnitude', fontsize=10)
            ax.set_title(label, fontsize=11)
            ax.grid(True, alpha=0.3)

        # Coherence phases (bottom row)
        for key, label, color, idx in coherences:
            ax = fig.add_subplot(gs[2, idx])
            ax.plot(results['t'], np.angle(results[key]), color=color, linewidth=2)
            ax.set_xlabel('Time', fontsize=10)
            ax.set_ylabel('Phase (rad)', fontsize=10)
            ax.set_title(f'{label} Phase', fontsize=11)
            ax.grid(True, alpha=0.3)

        fig.suptitle('Three-Level Optical Bloch Equations', fontsize=14, fontweight='bold', y=0.995)

        return fig


def example_usage():
    """Example demonstrating how to use the ThreeLevelOBE solver."""

    # Define system parameters
    params = SystemParameters(
        # Relaxation rates
        gamma_1=0.1,
        gamma_2=0.1,
        gamma_3=0.1,

        # Dephasing rates
        gamma_12=0.05,
        gamma_13=0.05,
        gamma_23=0.05,

        # Equilibrium populations (ground state in level 1)
        rho_11_0=1.0,
        rho_22_0=0.0,
        rho_33_0=0.0,

        # Coupling strengths (moderate values for numerical stability)
        B=0.5 + 0.0j,
        alpha_1=0.3 + 0.0j,
        alpha_2=0.3 + 0.0j,

        # Detunings and frequencies
        Delta_H=0.0,
        Delta_E=0.0,
        omega_H=5.0,
        omega_21=5.0
    )

    # Create solver
    solver = ThreeLevelOBE(params)

    # Solve for time 0 to 50
    t_span = (0, 50)
    t_eval = np.linspace(t_span[0], t_span[1], 1000)
    results = solver.solve(t_span, t_eval=t_eval)

    # Check if solution was successful
    if results['solution'].success:
        print("Solution successful!")
        print(f"Final populations: rho_11={results['rho_11'][-1]:.4f}, "
              f"rho_22={results['rho_22'][-1]:.4f}, rho_33={results['rho_33'][-1]:.4f}")
        print(f"Population conservation: {results['rho_11'][-1] + results['rho_22'][-1] + results['rho_33'][-1]:.6f}")
    else:
        print("Solution failed:", results['solution'].message)

    # Create plots
    ThreeLevelOBE.plot_all(results)
    plt.show()


if __name__ == "__main__":
    example_usage()
