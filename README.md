# TrajOpt

A Python-based trajectory optimization framework for hybrid zero dynamics using CasADi.

## Setup
Set the environment variable:
```
export AMBER_TRAJ_OPT=/path/to/repo/root
```

## Features

- Trajectory optimization for hybrid systems
- Support for multiple shooting methods
- Integration with CasADi for efficient optimization
- Visualization tools for trajectories

## Installation

### Option 1: Using Conda (Recommended)

1. Clone the repository:
```bash
git clone https://github.com/yourusername/TrajOpt.git
cd TrajOpt
```

2. Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate traj_opt
```

### Option 2: Using pip

1. Clone the repository:
```bash
git clone https://github.com/yourusername/TrajOpt.git
cd TrajOpt
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
TrajOpt/
├── src/
│   ├── __init__.py
│   ├── robot.py          # Robot model definitions
│   ├── dynamics.py       # System dynamics
│   ├── constraints.py    # Optimization constraints
│   ├── cost.py          # Cost functions
│   └── utils.py         # Utility functions
├── examples/
│   └── simple_hopper.py  # Example implementation
├── tests/
│   └── __init__.py
├── requirements.txt
├── environment.yml
└── README.md
```

## Usage

See the examples directory for usage examples. A basic example:

```python
from src.robot import Robot
from src.dynamics import HybridDynamics
from src.optimizer import TrajectoryOptimizer

# Create robot model
robot = Robot()

# Setup dynamics
dynamics = HybridDynamics(robot)

# Create optimizer
optimizer = TrajectoryOptimizer(dynamics)

# Solve trajectory optimization
solution = optimizer.solve()
```

## License

MIT License 