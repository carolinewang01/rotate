import os
import argparse
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vis.plot_globals import RESULTS_DIR

CACHE_FILENAME = "cached_summary_metrics.pkl"
HELDOUT_CURVES_CACHE_FILENAME = "cached_heldout_curves.pkl"

# Match by PREFIX: load_results_for_task appends suffixes (_renormalized,
# _merged<N>runs); an exact-name list would leave suffixed caches behind.
TARGET_PREFIXES = (
    CACHE_FILENAME.replace('.pkl', ''),
    HELDOUT_CURVES_CACHE_FILENAME.replace('.pkl', ''),
)


def is_cache_file(filename):
    return filename.startswith(TARGET_PREFIXES) and filename.endswith('.pkl')

def find_cache_files(results_dir):
    """Find all cache files in the results directory structure."""
    cache_files = []
    
    task_dirs = []
    
    lbf_dir = os.path.join(results_dir, "lbf")
    if os.path.exists(lbf_dir) and os.path.isdir(lbf_dir):
        task_dirs.append(lbf_dir)
    
    overcooked_dir = os.path.join(results_dir, "overcooked-v1")
    if os.path.exists(overcooked_dir) and os.path.isdir(overcooked_dir):
        for overcooked_task in os.listdir(overcooked_dir):
            task_path = os.path.join(overcooked_dir, overcooked_task)
            if os.path.isdir(task_path):
                task_dirs.append(task_path)
    
    for task_dir in task_dirs:
        print(f"Scanning task directory: {task_dir}")
        for method_dir in os.listdir(task_dir):
            method_path = os.path.join(task_dir, method_dir)
            
            if not os.path.isdir(method_path) or method_dir.startswith('.'):
                continue
                
            for version_dir in os.listdir(method_path):
                version_path = os.path.join(method_path, version_dir)
                
                if not os.path.isdir(version_path):
                    continue
                    
                for run_dir in os.listdir(version_path):
                    run_path = os.path.join(version_path, run_dir)
                    
                    if not os.path.isdir(run_path):
                        continue
                        
                    eval_metrics_dir = os.path.join(run_path, "heldout_eval_metrics")
                    if os.path.exists(eval_metrics_dir) and os.path.isdir(eval_metrics_dir):
                        for filename in sorted(os.listdir(eval_metrics_dir)):
                            if is_cache_file(filename):
                                cache_files.append(os.path.join(eval_metrics_dir, filename))
    
    return cache_files

def delete_files(file_list):
    """Delete all files in the given list."""
    for file_path in file_list:
        try:
            os.remove(file_path)
            print(f"Deleted: {file_path}")
        except Exception as e:
            print(f"Error deleting {file_path}: {e}")

def main():
    parser = argparse.ArgumentParser(description='Clean cache files from results directories')
    parser.add_argument('--results-dir', type=str, default=RESULTS_DIR,
                        help='Results directory (default: AHT_RESULTS_DIR or <repo>/results)')
    parser.add_argument('--force', action='store_true',
                        help='Delete files without confirmation')
    args = parser.parse_args()
    
    cache_files = find_cache_files(args.results_dir)
    
    if not cache_files:
        print("No cache files found.")
        return
    
    print(f"\nFound {len(cache_files)} cache files:")
    for i, file_path in enumerate(cache_files, 1):
        print(f"{i}. {file_path}")
    
    if not args.force:
        confirmation = input("\nDelete these files? (y/n): ")
        if confirmation.lower() != 'y':
            print("Operation cancelled.")
            return
    
    print("\nDeleting files...")
    delete_files(cache_files)
    print(f"\nDeleted {len(cache_files)} cache files.")

if __name__ == "__main__":
    main() 