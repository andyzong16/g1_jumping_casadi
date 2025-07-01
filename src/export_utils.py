import numpy as np
import yaml
from typing import Dict, List, Tuple, Optional
from scipy.optimize import minimize
import matplotlib.pyplot as plt


class BezierTrajectoryExporter:
    """Export trajectory optimization results as Bezier polynomial coefficients."""
    
    def __init__(self, robot, degree: int = 5):
        """
        Initialize the Bezier trajectory exporter.
        
        Args:
            robot: Robot object with joint information
            degree: Degree of Bezier polynomials (default: 5)
        """
        self.robot = robot
        self.degree = degree
        self.n_joints = robot.nj_act
        
    def bernstein_poly(self, t: float, i: int, n: int) -> float:
        """
        Compute Bernstein polynomial B_i^n(t).
        
        Args:
            t: Time parameter [0, 1]
            i: Index of Bernstein polynomial
            n: Degree of polynomial
            
        Returns:
            Value of Bernstein polynomial
        """
        if i < 0 or i > n:
            return 0.0
        return np.math.comb(n, i) * (t ** i) * ((1 - t) ** (n - i))
    
    def bezier_curve(self, t: float, control_points: np.ndarray) -> float:
        """
        Evaluate Bezier curve at time t.
        
        Args:
            t: Time parameter [0, 1]
            control_points: Control points of Bezier curve
            
        Returns:
            Value of Bezier curve at time t
        """
        n = len(control_points) - 1
        result = 0.0
        for i, point in enumerate(control_points):
            result += point * self.bernstein_poly(t, i, n)
        return result
    
    def fit_bezier_to_trajectory(self, trajectory: np.ndarray, times: np.ndarray) -> np.ndarray:
        """
        Fit Bezier curve to trajectory data.
        
        Args:
            trajectory: Joint trajectory data [n_joints, n_points]
            times: Time points [n_points]
            
        Returns:
            Control points for each joint [n_joints, degree+1]
        """
        # Normalize time to [0, 1]
        t_norm = (times - times[0]) / (times[-1] - times[0])
        
        n_joints = trajectory.shape[0]
        n_points = trajectory.shape[1]
        control_points = np.zeros((n_joints, self.degree + 1))
        
        for joint_idx in range(n_joints):
            # Objective function: minimize sum of squared errors
            def objective(cp):
                cp = cp.reshape(-1)
                error = 0.0
                for i, t in enumerate(t_norm):
                    predicted = self.bezier_curve(t, cp)
                    error += (predicted - trajectory[joint_idx, i]) ** 2
                return error
            
            # Initial guess: linear interpolation between start and end
            cp_init = np.linspace(trajectory[joint_idx, 0], 
                                trajectory[joint_idx, -1], 
                                self.degree + 1)
            
            # Optimize control points
            result = minimize(objective, cp_init, method='L-BFGS-B')
            control_points[joint_idx, :] = result.x
            
        return control_points
    
    def evaluate_bezier_trajectory(self, control_points: np.ndarray, 
                                 t_start: float, t_end: float, 
                                 n_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate Bezier trajectory at specified time points.
        
        Args:
            control_points: Control points [n_joints, degree+1]
            t_start: Start time
            t_end: End time
            n_points: Number of evaluation points
            
        Returns:
            Tuple of (times, trajectory_values)
        """
        times = np.linspace(t_start, t_end, n_points)
        t_norm = (times - t_start) / (t_end - t_start)
        
        trajectory = np.zeros((self.n_joints, n_points))
        for i, t in enumerate(t_norm):
            for joint_idx in range(self.n_joints):
                trajectory[joint_idx, i] = self.bezier_curve(t, control_points[joint_idx, :])
        
        return times, trajectory
    
    def export_trajectory_to_yaml(self, solution: Dict, output_path: str, 
                                joint_names: Optional[List[str]] = None) -> None:
        """
        Export trajectory solution as Bezier coefficients to YAML.
        
        Args:
            solution: Optimization solution dictionary
            output_path: Output YAML file path
            joint_names: Optional list of joint names
        """
        if joint_names is None:
            joint_names = [f"joint_{i}" for i in range(self.n_joints)]
        
        export_data = {
            'metadata': {
                'robot': 'G1',
                'bezier_degree': self.degree,
                'n_joints': self.n_joints,
                'joint_names': joint_names
            },
            'domains': {}
        }
        
        for domain_name, domain_data in solution.items():
            x_traj = domain_data['x']
            S = domain_data['S']
            N = x_traj.shape[1]
            dt = S / N
            
            # Extract joint trajectories (skip base DOF)
            base_size = self.robot.FLOATING_POS if not self.robot.planar else self.robot.PLANAR_FLOATING_POS
            joint_trajectories = x_traj[base_size:base_size+self.n_joints, :]
            
            # Create time array
            times = np.linspace(0, S, N)
            
            # Fit Bezier curves to each joint
            control_points = self.fit_bezier_to_trajectory(joint_trajectories, times)
            
            domain_info = {
                'duration': float(S),
                'n_nodes': N,
                'dt': float(dt),
                'joints': {}
            }
            
            for joint_idx, joint_name in enumerate(joint_names):
                domain_info['joints'][joint_name] = {
                    'control_points': control_points[joint_idx, :].tolist(),
                    'start_value': float(joint_trajectories[joint_idx, 0]),
                    'end_value': float(joint_trajectories[joint_idx, -1])
                }
            
            export_data['domains'][domain_name] = domain_info
        
        # Write to YAML file
        with open(output_path, 'w') as f:
            yaml.dump(export_data, f, default_flow_style=False, indent=2)
        
        print(f"Trajectory exported to {output_path}")
    
    def plot_trajectory_comparison(self, original_traj: np.ndarray, 
                                 control_points: np.ndarray,
                                 times: np.ndarray, 
                                 joint_names: Optional[List[str]] = None,
                                 save_path: Optional[str] = None) -> None:
        """
        Plot comparison between original trajectory and Bezier fit.
        
        Args:
            original_traj: Original trajectory data (discrete optimization points)
            control_points: Bezier control points
            times: Time points for original trajectory
            joint_names: Optional joint names for labels
            save_path: Optional path to save plot
        """
        if joint_names is None:
            joint_names = [f"Joint {i}" for i in range(self.n_joints)]
        
        # Evaluate Bezier trajectory at fine grid for smooth curve
        n_fine = 200  # Much finer grid for smooth Bezier curve
        bezier_times, bezier_traj = self.evaluate_bezier_trajectory(
            control_points, times[0], times[-1], n_fine
        )
        
        # Create subplots
        n_cols = min(4, self.n_joints)
        n_rows = (self.n_joints + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for joint_idx in range(self.n_joints):
            ax = axes[joint_idx]
            
            # Plot original discrete trajectory points
            ax.plot(times, original_traj[joint_idx, :], 'ko', 
                   markersize=4, linewidth=1, label='Optimization Points', alpha=0.7)
            
            # Plot smooth Bezier curve
            ax.plot(bezier_times, bezier_traj[joint_idx, :], 'b-', 
                   linewidth=2, label='Bezier Fit')
            
            # Plot control points
            t_norm = np.linspace(0, 1, self.degree + 1)
            t_control = times[0] + t_norm * (times[-1] - times[0])
            ax.plot(t_control, control_points[joint_idx, :], 'ro', 
                   markersize=6, label='Control Points')
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Joint Position (rad)')
            ax.set_title(f'{joint_names[joint_idx]}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(self.n_joints, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def load_trajectory_from_yaml(self, yaml_path: str) -> Dict:
        """
        Load trajectory from YAML file.
        
        Args:
            yaml_path: Path to YAML file
            
        Returns:
            Dictionary with trajectory data
        """
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        return data
    
    def evaluate_trajectory_at_time(self, trajectory_data: Dict, 
                                  domain_name: str, 
                                  t: float) -> np.ndarray:
        """
        Evaluate trajectory at specific time.
        
        Args:
            trajectory_data: Loaded trajectory data
            domain_name: Name of domain to evaluate
            t: Time to evaluate at
            
        Returns:
            Joint positions at time t
        """
        domain = trajectory_data['domains'][domain_name]
        duration = domain['duration']
        
        # Normalize time
        t_norm = t / duration
        
        joint_positions = np.zeros(self.n_joints)
        for joint_name, joint_data in domain['joints'].items():
            joint_idx = trajectory_data['metadata']['joint_names'].index(joint_name)
            control_points = np.array(joint_data['control_points'])
            joint_positions[joint_idx] = self.bezier_curve(t_norm, control_points)
        
        return joint_positions 
    

