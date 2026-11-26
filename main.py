import sys
import os
import subprocess

def main():
    # Get the absolute path of the directory where this main.py is located
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to your Modules directory and the runner script inside it
    # (Change 'Text2HBMRunner.py' to whatever your actual runner filename is)
    modules_dir = os.path.join(root_dir, "Modules")
    runner_script = os.path.join(modules_dir, "Text2HBMRunner.py")
    
    if not os.path.exists(runner_script):
        print(f"Error: Could not find the runner script at {runner_script}")
        sys.exit(1)

    # Build the command using the current python interpreter
    # and pass along all command-line arguments provided by the user
    cmd = [sys.executable, runner_script] + sys.argv[1:]
    
    try:
        # Run the process. Setting cwd=modules_dir ensures that relative file 
        # reads/writes inside your modules work as expected.
        result = subprocess.run(cmd, cwd=modules_dir)
        sys.exit(result.returncode)
    except Exception as e:
        print(f"An error occurred while running the tool: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()