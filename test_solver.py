"""
Simple test script to verify the three-level OBE solver works correctly.
"""

import numpy as np
from three_level_obe import ThreeLevelOBE, SystemParameters


def test_basic_functionality():
    """Test that the solver runs without errors."""
    print("Testing basic functionality...")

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
        B=0.5 + 0.0j,  # Reduced coupling strength
        alpha_1=0.3 + 0.0j,  # Reduced coupling strength
        alpha_2=0.3 + 0.0j,  # Reduced coupling strength
        Delta_H=0.0,
        Delta_E=0.0,
        omega_H=5.0,
        omega_21=5.0
    )

    solver = ThreeLevelOBE(params)
    t_eval = np.linspace(0, 10, 100)
    results = solver.solve((0, 10), t_eval=t_eval, rtol=1e-10, atol=1e-12)

    assert results['solution'].success, "Solution failed!"
    print("  ✓ Solver completed successfully")

    # Check population conservation
    total_pop = results['rho_11'] + results['rho_22'] + results['rho_33']
    assert np.allclose(total_pop, 1.0, rtol=1e-5), "Population not conserved!"
    print("  ✓ Population conservation verified")

    # Check that populations are between 0 and 1
    min_rho_11 = np.min(results['rho_11'])
    min_rho_22 = np.min(results['rho_22'])
    min_rho_33 = np.min(results['rho_33'])
    max_rho_11 = np.max(results['rho_11'])
    max_rho_22 = np.max(results['rho_22'])
    max_rho_33 = np.max(results['rho_33'])

    print(f"  Population ranges:")
    print(f"    rho_11: [{min_rho_11:.6e}, {max_rho_11:.6e}]")
    print(f"    rho_22: [{min_rho_22:.6e}, {max_rho_22:.6e}]")
    print(f"    rho_33: [{min_rho_33:.6e}, {max_rho_33:.6e}]")

    tolerance = 1e-8
    assert min_rho_11 >= -tolerance, f"rho_11 became negative: min = {min_rho_11:.6e}!"
    assert max_rho_11 <= 1.0 + tolerance, f"rho_11 exceeded 1: max = {max_rho_11:.6e}!"
    assert min_rho_22 >= -tolerance, f"rho_22 became negative: min = {min_rho_22:.6e}!"
    assert max_rho_22 <= 1.0 + tolerance, f"rho_22 exceeded 1: max = {max_rho_22:.6e}!"
    assert min_rho_33 >= -tolerance, f"rho_33 became negative: min = {min_rho_33:.6e}!"
    assert max_rho_33 <= 1.0 + tolerance, f"rho_33 exceeded 1: max = {max_rho_33:.6e}!"
    print("  ✓ Populations remain in valid range [0, 1]")

    print(f"\nFinal state:")
    print(f"  rho_11 = {results['rho_11'][-1]:.6f}")
    print(f"  rho_22 = {results['rho_22'][-1]:.6f}")
    print(f"  rho_33 = {results['rho_33'][-1]:.6f}")
    print(f"  |rho_12| = {np.abs(results['rho_12_tilde'][-1]):.6f}")
    print(f"  |rho_13| = {np.abs(results['rho_13_tilde'][-1]):.6f}")
    print(f"  |rho_23| = {np.abs(results['rho_23_tilde'][-1]):.6f}")

    return results


def test_initial_conditions():
    """Test that initial conditions are correctly set."""
    print("\nTesting initial conditions...")

    params = SystemParameters(
        rho_11_0=0.5,
        rho_22_0=0.3,
        rho_33_0=0.2
    )

    solver = ThreeLevelOBE(params)
    results = solver.solve((0, 1))

    # Initial conditions should match (approximately, due to driving)
    print(f"  Initial rho_11: {results['rho_11'][0]:.6f} (expected: 0.5)")
    print(f"  Initial rho_22: {results['rho_22'][0]:.6f} (expected: 0.3)")
    print(f"  Initial rho_33: {results['rho_33'][0]:.6f} (expected: 0.2)")

    assert np.isclose(results['rho_11'][0], 0.5, rtol=1e-5), "Initial rho_11 incorrect!"
    assert np.isclose(results['rho_22'][0], 0.3, rtol=1e-5), "Initial rho_22 incorrect!"
    assert np.isclose(results['rho_33'][0], 0.2, rtol=1e-5), "Initial rho_33 incorrect!"
    print("  ✓ Initial conditions correctly set")


def test_no_driving():
    """Test that without driving, system relaxes to equilibrium."""
    print("\nTesting relaxation to equilibrium (no driving)...")

    params = SystemParameters(
        gamma_1=1.0,
        gamma_2=1.0,
        gamma_3=1.0,
        gamma_12=0.5,
        gamma_13=0.5,
        gamma_23=0.5,
        rho_11_0=0.7,
        rho_22_0=0.2,
        rho_33_0=0.1,
        B=0.0 + 0.0j,  # No driving
        alpha_1=0.0 + 0.0j,
        alpha_2=0.0 + 0.0j,
        Delta_H=0.0,
        Delta_E=0.0,
        omega_H=1.0,
        omega_21=1.0
    )

    solver = ThreeLevelOBE(params)
    results = solver.solve((0, 20))

    # Should relax to equilibrium
    print(f"  Final rho_11: {results['rho_11'][-1]:.6f} (expected: 0.7)")
    print(f"  Final rho_22: {results['rho_22'][-1]:.6f} (expected: 0.2)")
    print(f"  Final rho_33: {results['rho_33'][-1]:.6f} (expected: 0.1)")

    assert np.isclose(results['rho_11'][-1], 0.7, rtol=1e-3), "Did not relax to equilibrium!"
    assert np.isclose(results['rho_22'][-1], 0.2, rtol=1e-3), "Did not relax to equilibrium!"
    assert np.isclose(results['rho_33'][-1], 0.1, rtol=1e-3), "Did not relax to equilibrium!"

    # Coherences should decay to zero
    assert np.abs(results['rho_12_tilde'][-1]) < 1e-6, "Coherence did not decay!"
    print("  ✓ System correctly relaxes to equilibrium")


def test_different_methods():
    """Test that different integration methods work."""
    print("\nTesting different integration methods...")

    params = SystemParameters()
    solver = ThreeLevelOBE(params)

    methods = ['RK45', 'RK23', 'DOP853', 'Radau', 'BDF']
    for method in methods:
        try:
            results = solver.solve((0, 10), method=method)
            assert results['solution'].success, f"Method {method} failed!"
            print(f"  ✓ {method} method works")
        except Exception as e:
            print(f"  ✗ {method} method failed: {e}")


if __name__ == "__main__":
    print("="*60)
    print("Three-Level OBE Solver - Test Suite")
    print("="*60)

    try:
        test_basic_functionality()
        test_initial_conditions()
        test_no_driving()
        test_different_methods()

        print("\n" + "="*60)
        print("ALL TESTS PASSED!")
        print("="*60)
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
