#!/usr/bin/env python3
"""
Process Killer Script
Finds and terminates Python processes by script name with graceful -> forceful escalation.
"""

import argparse
import psutil
import time
import sys
import signal
import os


def find_python_processes(process_name):
    """Find all Python processes running the specified script."""
    matching_processes = []
    
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            # Check if it's a Python process
            if proc.info['name'] and 'python' in proc.info['name'].lower():
                cmdline = proc.info['cmdline']
                if cmdline:
                    # Check if our target script is in the command line
                    for arg in cmdline:
                        if process_name in arg:
                            matching_processes.append(proc)
                            break
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            # Process disappeared or we don't have access
            continue
    
    return matching_processes


def terminate_process_gracefully(proc, timeout=5):
    """Attempt to terminate a process gracefully with SIGTERM."""
    try:
        print(f"Attempting graceful termination of PID {proc.pid}...")
        proc.terminate()
        
        # Wait for the process to terminate
        try:
            proc.wait(timeout=timeout)
            print(f"Process {proc.pid} terminated gracefully.")
            return True
        except psutil.TimeoutExpired:
            print(f"Process {proc.pid} did not terminate within {timeout} seconds.")
            return False
            
    except psutil.NoSuchProcess:
        print(f"Process {proc.pid} already terminated.")
        return True
    except psutil.AccessDenied:
        print(f"Access denied when trying to terminate process {proc.pid}.")
        return False


def kill_process_forcefully(proc):
    """Force kill a process with SIGKILL."""
    try:
        print(f"Force killing process {proc.pid}...")
        proc.kill()
        
        # Give it a moment to die
        time.sleep(1)
        
        if not proc.is_running():
            print(f"Process {proc.pid} force killed successfully.")
            return True
        else:
            print(f"Failed to force kill process {proc.pid}.")
            return False
            
    except psutil.NoSuchProcess:
        print(f"Process {proc.pid} already terminated.")
        return True
    except psutil.AccessDenied:
        print(f"Access denied when trying to force kill process {proc.pid}.")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Kill Python processes by script name with graceful -> forceful escalation"
    )
    parser.add_argument(
        "--process", 
        required=True, 
        help="Name of the Python script to kill (e.g., voice_generator.py)"
    )
    parser.add_argument(
        "--timeout", 
        type=int, 
        default=5, 
        help="Seconds to wait for graceful termination (default: 5)"
    )
    
    args = parser.parse_args()
    
    print(f"Searching for Python processes running '{args.process}'...")
    
    # Find matching processes
    processes = find_python_processes(args.process)
    
    if not processes:
        print(f"No Python processes found running '{args.process}'.")
        return 0
    
    print(f"Found {len(processes)} matching process(es):")
    for proc in processes:
        try:
            cmdline = ' '.join(proc.cmdline())
            print(f"  PID {proc.pid}: {cmdline}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            print(f"  PID {proc.pid}: <command line unavailable>")
    
    # Attempt graceful termination first
    surviving_processes = []
    for proc in processes:
        if not terminate_process_gracefully(proc, args.timeout):
            # Process survived graceful termination
            if proc.is_running():
                surviving_processes.append(proc)
    
    # Force kill any survivors
    if surviving_processes:
        print(f"\n{len(surviving_processes)} process(es) survived graceful termination. Using force...")
        for proc in surviving_processes:
            kill_process_forcefully(proc)
    
    # Final status check
    print(f"\nFinal status check...")
    still_running = []
    for proc in processes:
        try:
            if proc.is_running():
                still_running.append(proc)
        except psutil.NoSuchProcess:
            # Process is definitely gone
            pass
    
    if still_running:
        print(f"Warning: {len(still_running)} process(es) are still running:")
        for proc in still_running:
            print(f"  PID {proc.pid}")
        return 1
    else:
        print("All matching processes have been terminated successfully.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
