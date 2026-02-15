#!/usr/bin/env python3
"""
RGBD Odometry Batch Processing with Full Branch-and-Bound
Complete implementation matching C++ RGBD_odom.sh
"""

import argparse
import os
import sys
import time
from pathlib import Path

from rgbd_odom_bnb import load_lines, Config, GoL2L, save_result


def process_sequence(data_dir: str,
                     config_file: str,
                     output_file: str,
                     start_idx: int = 0,
                     end_idx: int = 398,
                     verbose: bool = False):
    """Process sequence with full Branch-and-Bound."""
    
    # Load config
    config = Config.from_file(config_file)
    
    # Clear output file
    if os.path.exists(output_file):
        os.remove(output_file)
    
    print(f"Processing sequence from {start_idx} to {end_idx}")
    print(f"Data directory: {data_dir}")
    print(f"Config: {config_file}")
    print(f"Output: {output_file}")
    print(f"Using FULL Branch-and-Bound (exact C++ port)")
    print("-" * 60)
    
    success_count = 0
    fail_count = 0
    total_time = 0.0
    
    for i in range(start_idx, end_idx + 1):
        model_file = os.path.join(data_dir, f"model_{i}.txt")
        data_file = os.path.join(data_dir, f"data_{i}.txt")
        
        if not os.path.exists(model_file):
            if verbose:
                print(f"Frame {i}: Model file not found")
            fail_count += 1
            continue
            
        if not os.path.exists(data_file):
            if verbose:
                print(f"Frame {i}: Data file not found")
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
            
            # Register with full BnB
            if not verbose:
                print(f"Frame {i}/{end_idx}... ", end='', flush=True)
            else:
                print(f"\nFrame {i}/{end_idx}")
                print("-" * 60)
            
            start_time = time.time()
            gol2l = GoL2L(lines_model, lines_data, config)
            R_opt, t_opt, cost = gol2l.register(verbose=verbose)
            elapsed = time.time() - start_time
            total_time += elapsed
            
            # Save result
            save_result(output_file, R_opt, t_opt, append=True)
            
            success_count += 1
            
            if not verbose:
                print(f"✓ {elapsed:.3f}s, inliers={gol2l.opt_inlier}")
            else:
                print(f"✓ Frame {i}: time={elapsed:.3f}s, inliers={gol2l.opt_inlier}")
                
        except Exception as e:
            print(f"✗ Frame {i}: Error - {e}")
            import traceback
            if verbose:
                traceback.print_exc()
            fail_count += 1
            continue
    
    print("\n" + "=" * 60)
    print("SEQUENCE PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Success: {success_count}/{end_idx - start_idx + 1}")
    print(f"Failed: {fail_count}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per frame: {total_time/max(success_count,1):.3f}s")
    print(f"Results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='RGBD Odometry Batch with Full BnB (Exact C++ Port)'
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
        help='Verbose output (shows BnB details for each frame)'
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