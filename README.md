# Three-Level Optical Bloch Equations Solver

A Python package for solving the optical Bloch equations for a three-level quantum system with two driving fields and relaxation/dephasing processes.

## Overview

This solver implements the time evolution of a three-level quantum system described by the following density matrix equations in the rotating wave approximation:

```latex
\dot{\rho}_{11} = -\gamma_1(\rho_{11} - \rho_{11}^0) + (i\tilde{B}\tilde{\rho}_{21} + i\alpha_1\tilde{\rho}_{31} + \text{c.c.})

\dot{\rho}_{22} = -\gamma_2(\rho_{22} - \rho_{22}^0) + (iB^*\tilde{\rho}_{12} + i\alpha_2\tilde{\rho}_{32} + \text{c.c.})

\dot{\rho}_{33} = -\gamma_3(\rho_{33} - \rho_{33}^0) + (i\alpha_1^*\tilde{\rho}_{13} + i\alpha_2^*\tilde{\rho}_{23} + \text{c.c.})

\dot{\tilde{\rho}}_{12} = (i\Delta_H - \gamma_{12})\tilde{\rho}_{12} + iB(\rho_{22} - \rho_{11}) + (i\alpha_1\tilde{\rho}_{32} - i\alpha_2^*\tilde{\rho}_{13})e^{-i\omega_H t}

\dot{\tilde{\rho}}_{13} = [i(\Delta_E + \omega_{21}) - \gamma_{13}]\tilde{\rho}_{13} + i\alpha_1(\rho_{33} - \rho_{11}) - i\alpha_2^*\tilde{\rho}_{12}e^{i\omega_H t} + i(Be^{i\omega_H t} + \text{c.c.})\tilde{\rho}_{23}

\dot{\tilde{\rho}}_{23} = (i\Delta_E - \gamma_{23})\tilde{\rho}_{23} + i\alpha_2(\rho_{33} - \rho_{22}) - i\alpha_1^*\tilde{\rho}_{21}e^{-i\omega_H t} + i(Be^{i\omega_H t} + \text{c.c.})\tilde{\rho}_{13}
```

## Installation

1. Clone this repository or download the files
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from three_level_obe import ThreeLevelOBE, SystemParameters
import numpy as np

# Define system parameters
params = SystemParameters(
    gamma_1=0.1,        # Relaxation rate for level 1
    gamma_2=0.1,        # Relaxation rate for level 2
    gamma_3=0.1,        # Relaxation rate for level 3
    gamma_12=0.05,      # Dephasing rate for 1-2 coherence
    gamma_13=0.05,      # Dephasing rate for 1-3 coherence
    gamma_23=0.05,      # Dephasing rate for 2-3 coherence
    rho_11_0=1.0,       # Equilibrium population in level 1
    rho_22_0=0.0,       # Equilibrium population in level 2
    rho_33_0=0.0,       # Equilibrium population in level 3
    B=2.0 + 0.0j,       # Coupling strength for 1-2 transition
    alpha_1=1.5 + 0.0j, # Coupling strength for 1-3 transition
    alpha_2=1.0 + 0.0j, # Coupling strength for 2-3 transition
    Delta_H=0.0,        # Detuning for 1-2 transition
    Delta_E=0.0,        # Detuning for 2-3 transition
    omega_H=5.0,        # Rotating frame frequency for 1-2
    omega_21=5.0        # Frequency difference between levels 2 and 1
)

# Create solver and solve
solver = ThreeLevelOBE(params)
t_eval = np.linspace(0, 50, 1000)
results = solver.solve((0, 50), t_eval=t_eval)

# Plot results
solver.plot_all(results)
```

## Features

- **Efficient numerical integration**: Uses `scipy.integrate.solve_ivp` with adaptive step-size control
- **Complex number handling**: Properly handles complex coherences and coupling strengths
- **Visualization tools**: Built-in plotting functions for populations and coherences
- **Parameter validation**: Checks that equilibrium populations sum to 1
- **Flexible**: Supports various integration methods (RK45, RK23, DOP853, etc.)

## System Parameters

The `SystemParameters` class contains all physical parameters:

### Relaxation Rates
- `gamma_1`, `gamma_2`, `gamma_3`: Population relaxation rates (decay rates) for each level
- `gamma_12`, `gamma_13`, `gamma_23`: Dephasing rates for coherences

### Equilibrium Populations
- `rho_11_0`, `rho_22_0`, `rho_33_0`: Steady-state populations (must sum to 1)

### Coupling Strengths
- `B`: Complex coupling strength for the 1-2 transition
- `alpha_1`: Complex coupling strength for the 1-3 transition
- `alpha_2`: Complex coupling strength for the 2-3 transition

### Frequencies and Detunings
- `Delta_H`: Detuning for the 1-2 transition
- `Delta_E`: Detuning for the 2-3 transition
- `omega_H`: Rotating frame frequency
- `omega_21`: Energy difference between levels 2 and 1 (in frequency units)

## Examples

The `examples.py` file contains several demonstrations:

### Run all examples:
```bash
python examples.py all
```

### Run a specific example:
```bash
python examples.py 1  # Basic example
python examples.py 2  # Resonant two-photon transition
python examples.py 3  # Detuned system
python examples.py 4  # Rabi oscillations
python examples.py 5  # Parameter scan
```

### Run custom parameters example:
```bash
python example_custom_parameters.py 1  # Single run
python example_custom_parameters.py 2  # Scan over Delta_E
python example_custom_parameters.py 3  # Scan over preparation detuning
```

This example demonstrates initial state preparation via detuned Rabi oscillation, creating a coherent superposition between levels 1 and 2.

### Example 1: Basic Three-Level System
Demonstrates a simple case with moderate coupling strengths and equal relaxation rates.

### Example 2: Resonant Two-Photon Transition
Shows efficient population transfer to the third level under resonant conditions (Delta_H = Delta_E = 0).

### Example 3: Detuned System
Illustrates the effect of detuning on population dynamics.

### Example 4: Rabi Oscillations
Uses very weak damping to observe coherent Rabi oscillations between levels.

### Example 5: Parameter Scan
Scans over different coupling strengths to show how they affect steady-state populations.

## API Reference

### ThreeLevelOBE Class

#### `__init__(params: SystemParameters)`
Initialize the solver with system parameters.

#### `solve(t_span, y0=None, t_eval=None, method='RK45', **kwargs)`
Solve the optical Bloch equations.

**Parameters:**
- `t_span`: Tuple `(t_start, t_end)` for integration
- `y0`: Initial state vector (optional, defaults to equilibrium with zero coherences)
- `t_eval`: Times at which to store solution (optional)
- `method`: Integration method (default: 'RK45')
- `**kwargs`: Additional arguments passed to `solve_ivp`

**Returns:**
Dictionary containing:
- `'t'`: time points
- `'rho_11'`, `'rho_22'`, `'rho_33'`: populations
- `'rho_12_tilde'`, `'rho_13_tilde'`, `'rho_23_tilde'`: coherences (complex)
- `'solution'`: raw solution object from `solve_ivp`

#### `plot_populations(results, figsize=(10, 6))`
Plot populations as a function of time.

#### `plot_coherences(results, figsize=(12, 8))`
Plot coherence magnitudes and phases.

#### `plot_all(results, figsize=(14, 10))`
Create comprehensive plot with populations and coherences.

## Physical Interpretation

### Energy Level Structure
```
    Level 3  ___________
               ↑      ↓
            α₁ |      | α₂
               |      |
    Level 2  __|______|__
               ↑      ↓
               |  B   |
               |      |
    Level 1  __|______|__
```

### Key Physical Processes

1. **Population Relaxation**: Described by γ₁, γ₂, γ₃
   - Drives populations back to equilibrium values
   - Represents spontaneous emission and other incoherent processes

2. **Dephasing**: Described by γ₁₂, γ₁₃, γ₂₃
   - Destroys quantum coherence between levels
   - Often includes both relaxation and pure dephasing contributions

3. **Coherent Coupling**:
   - `B`: Drives 1↔2 transition (e.g., from a laser field)
   - `α₁`: Drives 1↔3 transition
   - `α₂`: Drives 2↔3 transition

4. **Detunings**:
   - `Delta_H`: How far the 1-2 driving field is from resonance
   - `Delta_E`: Detuning for 2-3 transition

## Physical Units

All parameters should be expressed in consistent units. A common choice is:
- **Frequencies/Detunings**: Angular frequency (rad/s)
- **Relaxation/Dephasing rates**: Angular frequency (rad/s)
- **Coupling strengths**: Angular frequency (rad/s) - related to Rabi frequency
- **Time**: Inverse angular frequency (s)

Alternatively, you can work in dimensionless units by scaling all frequencies by a characteristic frequency.

## Conservation Laws

The solver automatically checks for:
- **Population conservation**: ρ₁₁ + ρ₂₂ + ρ₃₃ = 1 at all times
- **Hermiticity**: ρ₁₂ = ρ₂₁*, etc. (enforced by construction)

## Tips for Use

1. **Choosing time scales**: The integration time should be long enough to reach steady state, typically several times 1/γ_min where γ_min is the smallest relaxation rate.

2. **Initial conditions**: By default, the system starts in the equilibrium state with zero coherences. You can specify custom initial conditions through the `y0` parameter.

3. **Stiff equations**: For systems with widely separated time scales, consider using `method='Radau'` or `method='BDF'` which handle stiff equations better.

4. **Accuracy**: For high-precision results, use `rtol` and `atol` parameters:
   ```python
   results = solver.solve((0, 100), rtol=1e-9, atol=1e-12)
   ```

## Troubleshooting

### Solution fails to converge
- Try a different integration method (`method='RK45'`, `'RK23'`, `'DOP853'`, `'Radau'`, `'BDF'`)
- Adjust tolerances (`rtol`, `atol`)
- Check that parameters are physically reasonable

### Populations become negative or exceed 1
- This usually indicates numerical errors
- Try stricter tolerances
- Check for extremely large coupling strengths or detunings

### Oscillations don't damp out
- Increase integration time
- Check that relaxation rates are non-zero
- Verify that equilibrium populations are correctly specified

## License

MIT License - feel free to use and modify for your research or educational purposes.

## Citation

If you use this code in your research, please cite it appropriately and reference the optical Bloch equations.

## References

1. C. Cohen-Tannoudji, J. Dupont-Roc, and G. Grynberg, "Atom-Photon Interactions" (Wiley, 1992)
2. M. O. Scully and M. S. Zubairy, "Quantum Optics" (Cambridge University Press, 1997)
3. R. W. Boyd, "Nonlinear Optics" (Academic Press, 2008)

## Contact

For questions, issues, or contributions, please open an issue on GitHub.
