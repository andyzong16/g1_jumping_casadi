#!/usr/bin/env python3
"""Export solution files to Hugging Face dataset.

Usage:
    python export_to_hf.py <folder_path> <repo_id>

Example:
    python export_to_hf.py results/gait_lib/walking username/dataset-name
"""

import argparse
import sys
from pathlib import Path


def export_to_hf(folder_path: str, repo_id: str):
    """Upload all solution YAML files from folder to Hugging Face.

    Args:
        folder_path: Path to folder containing solution files
        repo_id: Hugging Face repository ID (username/dataset-name)
    """
    try:
        from huggingface_hub import HfApi, repo_exists, login, whoami
    except ImportError:
        print("Error: huggingface_hub is not installed.")
        print("Install it with: pip install huggingface_hub")
        sys.exit(1)

    try:
        whoami()
        print("HF already logged in.")
    except Exception:
        print("Not authenticated, logging in...")
        login()

    print(f"[DEBUG] Uploading policy to Hugging Face repository: {repo_id}")

    # Check if repository exists
    if not repo_exists(repo_id):
        print(f"[ERROR] Repository {repo_id} does not exist. Please create it first.")
        sys.exit(1)

    folder = Path(folder_path)
    if not folder.exists():
        print(f"Error: Folder '{folder_path}' does not exist")
        sys.exit(1)

    # Find all YAML files with "solution" in the name
    solution_files = [f for f in folder.glob("*.yaml") if "solution" in f.name]

    if not solution_files:
        print(f"No solution files found in {folder_path}")
        sys.exit(1)

    print(f"Found {len(solution_files)} solution file(s):")
    for f in solution_files:
        print(f"  - {f.name}")

    # Upload to Hugging Face
    api = HfApi()

    # Put files in trajectories/{folder_name}
    folder_name = folder.name
    path_in_repo = f"trajectories/{folder_name}"

    print(f"\nUploading to {repo_id}/{path_in_repo}...")
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        allow_patterns="*solution*.yaml",
    )

    print(f"\n✅ Upload complete!")
    print(f"View at: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Export solution files to Hugging Face")
    parser.add_argument("folder", help="Path to folder containing solution files")
    parser.add_argument("repo_id", help="Hugging Face repository ID (username/dataset-name)")

    args = parser.parse_args()
    export_to_hf(args.folder, args.repo_id)


if __name__ == "__main__":
    main()
