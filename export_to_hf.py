#!/usr/bin/env python3
"""Export solution files to Hugging Face dataset.

Usage:
    python export_to_hf.py <config_folder> <repo_id> [--run <run_folder>]

Examples:
    # Upload the newest run from results/walking/
    python export_to_hf.py walking username/dataset-name

    # Upload a specific timestamped run
    python export_to_hf.py walking username/dataset-name --run 2026-02-18_14-30-00_forward_walking_config
"""

import argparse
import sys
from pathlib import Path


def find_newest_run(results_folder: Path) -> Path:
    """Find the newest timestamped run folder in a results directory.

    Args:
        results_folder: Path to the results/<config_folder>/ directory.

    Returns:
        Path to the newest run folder.
    """
    subdirs = sorted(
        [d for d in results_folder.iterdir() if d.is_dir()],
        key=lambda d: d.name,
        reverse=True,
    )
    if not subdirs:
        print(f"No run folders found in {results_folder}")
        sys.exit(1)
    return subdirs[0]


def export_to_hf(folder_path: str, repo_id: str, config_folder: str):
    """Upload all solution YAML files from folder to Hugging Face.

    Args:
        folder_path: Path to folder containing solution files.
        repo_id: Hugging Face repository ID (username/dataset-name).
        config_folder: Config folder name (e.g. 'running') to preserve in the upload path.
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

    print(f"Uploading to Hugging Face repository: {repo_id}")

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
    path_in_repo = f"trajectories/{config_folder}/{folder_name}"

    print(f"\nUploading to {repo_id}/{path_in_repo}...")
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        allow_patterns="*solution*.yaml",
    )

    print(f"\nUpload complete!")
    print(f"View at: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Export solution files to Hugging Face"
    )
    parser.add_argument(
        "--config_folder",
        help="Config folder name under results/ (e.g. 'walking', 'running')",
    )
    parser.add_argument(
        "--repo_id",
        help="Hugging Face repository ID (username/dataset-name)",
    )
    parser.add_argument(
        "--run",
        default=None,
        help="Specific timestamped run folder name "
             "(default: newest run in results/<config_folder>/)",
    )

    args = parser.parse_args()

    results_folder = Path("results") / args.config_folder
    if not results_folder.exists():
        print(f"Error: Results folder '{results_folder}' does not exist")
        sys.exit(1)

    if args.run:
        run_folder = results_folder / args.run
        if not run_folder.exists():
            print(f"Error: Run folder '{run_folder}' does not exist")
            sys.exit(1)
    else:
        run_folder = find_newest_run(results_folder)
        print(f"Using newest run: {run_folder.name}")

    export_to_hf(str(run_folder), args.repo_id, args.config_folder)


if __name__ == "__main__":
    main()
