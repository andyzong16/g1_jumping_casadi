from stl import mesh
import glob
import os


import pymeshlab
import os

# Paths
in_path = "/home/amy/gitrepo/traj_opt/rsc/g1/meshes/m4.STL"
out_path = "/home/amy/gitrepo/traj_opt/rsc/g1/meshes/reduced_m4.stl"

# Create mesh processing set
ms = pymeshlab.MeshSet()
ms.load_new_mesh(in_path)

# Simplify to 10,000 faces
ms.meshing_decimation_quadric_edge_collapse(targetfacenum=10000)

# Optional: Center the mesh at origin
# ms.compute_matrix_from_translation(traslmethod='centerbarycenter')
# ms.transform_apply_matrix()

# # Optional: Scale (e.g., mm → meters)
# ms.compute_matrix_from_scaling(scalefactor=0.001)
# ms.transform_apply_matrix()

# Save simplified STL
ms.save_current_mesh(out_path)
print(f"Saved simplified mesh to {out_path}")



# # Set your mesh directory
# mesh_dir = 'rsc/g1/mesh'
# scale = 0.001  # mm to m

# # Backup directory (optional, but recommended)
# backup_dir = os.path.join(mesh_dir, 'backup_mm')
# os.makedirs(backup_dir, exist_ok=True)

# # for filename in glob.glob(os.path.join(mesh_dir, '*.STL')):
# filename = "/home/amy/gitrepo/traj_opt/rsc/g1/meshes/m4.STL"
# print(f"Scaling {filename} ...")
# # Backup original
# backup_path = os.path.join(backup_dir, os.path.basename(filename))
# if not os.path.exists(backup_path):
#     os.rename(filename, backup_path)
# else:
#     print(f"Backup already exists for {filename}, skipping backup.")

# # Load, scale, and save
# m = mesh.Mesh.from_file(backup_path)

# m.vectors *= scale
# m.save(filename)
# print(f"Saved scaled mesh to {filename}")

# print("All meshes scaled to meters!")