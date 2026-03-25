#!/usr/bin/env python3
"""Evaluate all Bezier curves in a solution YAML at a given time."""

import argparse
import yaml
import numpy as np
from scipy.special import comb


def bernstein_poly(i, n, t):
    """Compute Bernstein polynomial B_i^n(t).

    Args:
        i: Index of the basis function.
        n: Degree of the polynomial.
        t: Normalized time value(s) in [0, 1].

    Returns:
        Bernstein polynomial value(s).
    """
    return comb(n, i) * (t ** i) * ((1 - t) ** (n - i))


def evaluate_bezier(coeffs, t):
    """Evaluate Bezier polynomial at normalized time t.

    Args:
        coeffs: Array of Bezier coefficients (length = degree + 1).
        t: Normalized time value in [0, 1].

    Returns:
        Evaluated polynomial value.
    """
    n = len(coeffs) - 1
    result = 0.0
    for i in range(n + 1):
        result += coeffs[i] * bernstein_poly(i, n, t)
    return result


def load_yaml(filepath):
    """Load a YAML file.

    Args:
        filepath: Path to the YAML file.

    Returns:
        Parsed YAML data as a dictionary.
    """
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def find_domain_at_time(solution, time):
    """Find which domain contains the given time.

    Args:
        solution: Loaded solution dictionary.
        time: Absolute time in seconds.

    Returns:
        Tuple of (domain_name, domain_data, t_normalized).

    Raises:
        ValueError: If time is outside the solution duration.
    """
    domain_sequence = solution.get('domain_sequence', [])

    if not domain_sequence:
        # Single domain case - find the first domain key
        for key in solution:
            if isinstance(solution[key], dict) and 'T' in solution[key]:
                domain_sequence = [key]
                break

    cumulative_time = 0.0
    for domain_name in domain_sequence:
        domain_data = solution[domain_name]
        T = domain_data['T']
        if isinstance(T, list):
            T = T[0]

        if time < cumulative_time + T:
            t_normalized = (time - cumulative_time) / T
            return domain_name, domain_data, t_normalized

        cumulative_time += T

    # Time is at or past the end - use the last domain at t=1
    last_domain = domain_sequence[-1]
    return last_domain, solution[last_domain], 1.0


def evaluate_all_beziers(domain_data, t_norm):
    """Evaluate all Bezier curves in a domain at normalized time.

    Args:
        domain_data: Domain dictionary from solution YAML.
        t_norm: Normalized time in [0, 1].

    Returns:
        Dictionary with evaluated values organized by category.
    """
    bezier_coeffs = domain_data.get('bezier_coeffs', {})
    results = {}

    if not isinstance(bezier_coeffs, dict):
        # Flat format - can't easily parse without constraint_specs
        return {'raw_coeffs': 'Flat coefficient format - use structured YAML'}

    # Evaluate joints
    if 'joints' in bezier_coeffs:
        results['joints'] = {}
        for joint_name, coeffs in bezier_coeffs['joints'].items():
            results['joints'][joint_name] = evaluate_bezier(coeffs, t_norm)

    # Evaluate frames (position and orientation)
    if 'frames' in bezier_coeffs:
        results['frames'] = {}
        for frame_name, frame_data in bezier_coeffs['frames'].items():
            results['frames'][frame_name] = {}
            for axis, coeffs in frame_data.items():
                results['frames'][frame_name][axis] = evaluate_bezier(coeffs, t_norm)

    # Evaluate joint velocities
    if 'joint_vels' in bezier_coeffs:
        results['joint_vels'] = {}
        for joint_name, coeffs in bezier_coeffs['joint_vels'].items():
            results['joint_vels'][joint_name] = evaluate_bezier(coeffs, t_norm)

    # Evaluate frame velocities
    if 'frame_vels' in bezier_coeffs:
        results['frame_vels'] = {}
        for frame_name, frame_data in bezier_coeffs['frame_vels'].items():
            results['frame_vels'][frame_name] = {}
            for axis, coeffs in frame_data.items():
                results['frame_vels'][frame_name][axis] = evaluate_bezier(coeffs, t_norm)

    return results


def print_results(domain_name, t_norm, results):
    """Print evaluation results in a table format.

    Args:
        domain_name: Name of the domain.
        t_norm: Normalized time value.
        results: Dictionary of evaluated Bezier values.
    """
    print(f"\nDomain: {domain_name}, Normalized time: {t_norm:.4f}")
    print(f"{'Output Name':<40} {'Value':>12}")
    print("-" * 40 + " " + "-" * 12)

    has_positions = 'frames' in results or 'joints' in results
    has_velocities = 'frame_vels' in results or 'joint_vels' in results

    if 'frames' in results:
        for frame_name, axes in results['frames'].items():
            for axis, value in axes.items():
                name = f"{frame_name}:{axis}"
                print(f"{name:<40} {value:>12.5f}")

    if 'joints' in results:
        for joint_name, value in results['joints'].items():
            print(f"{joint_name:<40} {value:>12.5f}")

    if has_positions and has_velocities:
        print("-" * 40 + " " + "-" * 12)

    if 'frame_vels' in results:
        for frame_name, axes in results['frame_vels'].items():
            for axis, value in axes.items():
                name = f"{frame_name}:{axis}_vel"
                print(f"{name:<40} {value:>12.5f}")

    if 'joint_vels' in results:
        for joint_name, value in results['joint_vels'].items():
            name = f"{joint_name}_vel"
            print(f"{name:<40} {value:>12.5f}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Bezier curves in a solution YAML at a given time.'
    )
    parser.add_argument(
        '--solution', '-s',
        required=True,
        help='Path to the solution YAML file'
    )
    parser.add_argument(
        '--time', '-t',
        type=float,
        required=True,
        help='Time in seconds to evaluate at'
    )

    args = parser.parse_args()

    # Load solution
    solution = load_yaml(args.solution)

    # Find domain and normalized time
    domain_name, domain_data, t_norm = find_domain_at_time(solution, args.time)

    # Evaluate all Bezier curves
    results = evaluate_all_beziers(domain_data, t_norm)

    # Print results
    print(f"\nEvaluating at time = {args.time:.4f}s")
    print_results(domain_name, t_norm, results)


if __name__ == '__main__':
    main()
