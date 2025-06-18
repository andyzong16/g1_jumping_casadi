from stl import mesh
import glob
import os

# Set your mesh directory
mesh_dir = 'rsc/mesh'
scale = 0.001  # mm to m

# Backup directory (optional, but recommended)
backup_dir = os.path.join(mesh_dir, 'backup_mm')
os.makedirs(backup_dir, exist_ok=True)

for filename in glob.glob(os.path.join(mesh_dir, '*.STL')):
    print(f"Scaling {filename} ...")
    # Backup original
    backup_path = os.path.join(backup_dir, os.path.basename(filename))
    if not os.path.exists(backup_path):
        os.rename(filename, backup_path)
    else:
        print(f"Backup already exists for {filename}, skipping backup.")

    # Load, scale, and save
    m = mesh.Mesh.from_file(backup_path)
    m.vectors *= scale
    m.save(filename)
    print(f"Saved scaled mesh to {filename}")

print("All meshes scaled to meters!")