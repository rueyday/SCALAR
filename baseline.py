#!/usr/bin/env python3
"""
RGBD Odometry Batch Processing
Python equivalent of RGBD_odom.sh

Processes a sequence of line feature files for RGBD odometry.

Usage:
    python rgbd_odom_batch.py --data_dir ./data/office0 --config config_line.txt --start 0 --end 398
    
This mimics the behavior of:
    for var in {0..398}; do
        ./build/GoL2L ./data/office0/model_$var.txt ./data/office0/data_$var.txt ./config_line.txt ./data/office0_delta.txt
    done
"""

import argparse
import os
import sys
from pathlib import Path
import time

# Import the registration module
from rgbd_odom_exact import load_lines, Config, register_lines, save_result


def process_sequence(data_dir: str,
                     config_file: str,
                     output_file: str,
                     start_idx: int = 0,
                     end_idx: int = 398,
                     verbose: bool = False):
    """
    Process a sequence of RGBD frames.
    
    Args:
        data_dir: Directory containing model_N.txt and data_N.txt files
        config_file: Configuration file
        output_file: Output file for trajectory
        start_idx: Starting frame index
        end_idx: Ending frame index
        verbose: Verbose output
    """
    # Load config
    config = Config.from_file(config_file)
    
    # Clear output file
    if os.path.exists(output_file):
        os.remove(output_file)
    
    print(f"Processing sequence from {start_idx} to {end_idx}")
    print(f"Data directory: {data_dir}")
    print(f"Config: {config_file}")
    print(f"Output: {output_file}")
    print("-" * 60)
    
    success_count = 0
    fail_count = 0
    total_time = 0.0
    
    for i in range(start_idx, end_idx + 1):
        model_file = os.path.join(data_dir, f"model_{i}.txt")
        data_file = os.path.join(data_dir, f"data_{i}.txt")
        
        # Check if files exist
        if not os.path.exists(model_file):
            if verbose:
                print(f"Frame {i}: Model file not found - {model_file}")
            fail_count += 1
            continue
            
        if not os.path.exists(data_file):
            if verbose:
                print(f"Frame {i}: Data file not found - {data_file}")
            fail_count += 1
            continue
        
        try:
            # Load lines
            lines_model = load_lines(model_file)
            lines_data = load_lines(data_file)
            
            if len(lines_model) == 0 or len(lines_data) == 0:
                if verbose:
                    print(f"Frame {i}: Empty line set")
                fail_count += 1
                continue
            
            # Register
            start_time = time.time()
            R_opt, t_opt, cost = register_lines(
                lines_model,
                lines_data,
                config,
                verbose=False
            )
            elapsed = time.time() - start_time
            total_time += elapsed
            
            # Save result
            save_result(output_file, R_opt, t_opt, append=True)
            
            success_count += 1
            
            if verbose or (i % 10 == 0):
                print(f"Frame {i}/{end_idx}: cost={cost:.6f}, time={elapsed:.3f}s")
                
        except Exception as e:
            print(f"Frame {i}: Error - {e}")
            fail_count += 1
            continue
    
    print("-" * 60)
    print(f"Processing complete!")
    print(f"  Success: {success_count}/{end_idx - start_idx + 1}")
    print(f"  Failed: {fail_count}")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Average time per frame: {total_time/max(success_count,1):.3f}s")
    print(f"Results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='RGBD Odometry Batch Processing (Python version of RGBD_odom.sh)'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Directory containing model_N.txt and data_N.txt files'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config_line.txt',
        help='Configuration file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file (default: <data_dir_name>_delta.txt)'
    )
    parser.add_argument(
        '--start',
        type=int,
        default=0,
        help='Starting frame index'
    )
    parser.add_argument(
        '--end',
        type=int,
        default=398,
        help='Ending frame index'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    # Default output file
    if args.output is None:
        data_dir_name = os.path.basename(os.path.normpath(args.data_dir))
        args.output = f"{data_dir_name}_delta.txt"
    
    # Process sequence
    process_sequence(
        args.data_dir,
        args.config,
        args.output,
        args.start,
        args.end,
        args.verbose
    )


if __name__ == "__main__":
    main()