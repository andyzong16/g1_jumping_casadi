"""
Remote Meshcat Visualization Setup
=================================
If you are running this script on a remote server (e.g., via SSH or VS Code Remote SSH), you need to forward port 7000 to your local machine to view the Meshcat window in your browser.

Option 1: VS Code Remote SSH
----------------------------
- Use the "Ports" tab in VS Code to forward port 7000.
- Then open http://localhost:7000 in your local browser.

Option 2: Manual SSH Port Forwarding
------------------------------------
From your local terminal, run:
    ssh -L 7000:localhost:7000 username@remote-ip
Then open http://localhost:7000 in your local browser.

Run this script after setting up port forwarding.
"""

import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import os

repo_root = os.environ.get("AMBER_TRAJ_OPT")

if repo_root is not None:
    print("AMBER_TRAJ_OPT =", repo_root)
    urdf_path = repo_root + "/rsc/amber.urdf"
    mesh_dir = repo_root + "/rsc"  # Point to rsc directory, not mesh subdirectory
else:
    print("AMBER_TRAJ_OPT is not set")
    raise SystemExit

# Load all models from URDF
model, collision_model, visual_model = pin.buildModelsFromUrdf(urdf_path, mesh_dir)

# Create the visualizer with all models
viz = MeshcatVisualizer(model, collision_model, visual_model)

# Start Meshcat viewer
viz.initViewer(open=True)
viz.loadViewerModel()

# Use a neutral configuration (or set your own)
q = pin.neutral(model)
viz.display(q)


print("\nVisualization ready!")
print("Open http://localhost:7000 in your browser.")
input("Press Enter to exit...") 