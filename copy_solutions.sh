#!/bin/bash

# Script to copy solution YAML files from gait library results to a specified directory

# Default source and destination directories
SOURCE_DIR="results/gait_lib"
DEST_DIR="../robot_rl/source/robot_rl/robot_rl/assets/robots/gait_library"

# Solution file pattern - can be easily modified
SOLUTION_FILE_PATTERN="*solution*.yaml"
DEST_FILE_PATTERN="full_solution_"

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -s, --source DIR     Source directory (default: $SOURCE_DIR)"
    echo "  -d, --dest DIR       Destination directory (default: $DEST_DIR)"
    echo "  -p, --pattern PREFIX Destination file pattern prefix (default: $DEST_FILE_PATTERN)"
    echo "  -h, --help           Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 -d /path/to/destination"
    echo "  $0 --source results/gait_lib --dest my_solutions"
    echo "  $0 -p 'solution_' -d my_solutions"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -s|--source)
            SOURCE_DIR="$2"
            shift 2
            ;;
        -d|--dest)
            DEST_DIR="$2"
            shift 2
            ;;
        -p|--pattern)
            DEST_FILE_PATTERN="$2"
            shift 2
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

# Check if source directory exists
if [[ ! -d "$SOURCE_DIR" ]]; then
    echo "Error: Source directory '$SOURCE_DIR' does not exist!"
    exit 1
fi

# Create destination directory if it doesn't exist
mkdir -p "$DEST_DIR"

echo "Copying solution files from '$SOURCE_DIR' to '$DEST_DIR'..."

# Counter for copied files
copied_count=0

# Find all result directories and copy solution files
for result_dir in "$SOURCE_DIR"/result_*; do
    if [[ -d "$result_dir" ]]; then
        # Extract velocity from directory name
        velocity=$(basename "$result_dir" | sed 's/result_//')
        
        # Find solution files matching the pattern
        solution_files=("$result_dir"/$SOLUTION_FILE_PATTERN)
        
        # Check if any files match the pattern
        if [[ ${#solution_files[@]} -gt 0 && -f "${solution_files[0]}" ]]; then
            for solution_file in "${solution_files[@]}"; do
                if [[ -f "$solution_file" ]]; then
                    # Extract base filename without extension for renaming
                    base_name=$(basename "$solution_file" .yaml)
                    dest_file="$DEST_FILE_PATTERN${velocity}.yaml"

                    # Copy the file with new name
                    cp "$solution_file" "$DEST_DIR/$dest_file"
                    echo "✓ Copied: $(basename "$solution_file") -> $dest_file"
                    ((copied_count++))
                fi
            done
        else
            echo "⚠ Warning: No solution files found matching pattern '$SOLUTION_FILE_PATTERN' in $result_dir"
        fi
    fi
done

echo ""
echo "Copy operation complete!"
echo "Total files copied: $copied_count"
echo "Destination directory: $DEST_DIR"

# List the copied files
if [[ $copied_count -gt 0 ]]; then
    echo ""
    echo "Copied files:"
    ls -la "$DEST_DIR"/*.yaml 2>/dev/null | awk '{print "  " $9 " (" $5 " bytes)"}'
fi 