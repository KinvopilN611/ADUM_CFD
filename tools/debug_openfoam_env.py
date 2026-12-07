
import os
import sys

# Add the current directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from openfoam_runner.runner import OpenFOAMRunner
except ImportError:
    # If running from Code/ root
    try:
        from openfoam_runner.runner import OpenFOAMRunner
    except ImportError:
        print("Could not import OpenFOAMRunner. Make sure you are running this from the 'Code' directory.")
        sys.exit(1)

def main():
    print("=== OpenFOAM Environment Diagnostic Tool ===")
    print(f"Current Working Directory: {os.getcwd()}")
    
    # Dummy paths
    work_dir = os.path.join(os.getcwd(), "debug_of_work")
    stl_path = "dummy_path" # Not checked in check_environment usually, only later in generation
    
    print("\nInitializing OpenFOAMRunner...")
    runner = OpenFOAMRunner(work_dir, stl_path)
    
    print("\nRunning Environment Check...")
    try:
        success = runner.check_environment()
        if success:
            print("\n[SUCCESS] Environment check passed! WSL and OpenFOAM seem accessible.")
        else:
            print("\n[FAILURE] Environment check failed.")
            print("Please review the messages above for details.")
    except Exception as e:
        print(f"\n[ERROR] An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
