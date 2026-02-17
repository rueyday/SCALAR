#!/usr/bin/env python3
"""
Utility to convert C++ RGBD_odom output (7 columns) to TUM format (8 columns).

The C++ code outputs:
    t_x t_y t_z q_x q_y q_z q_w

TUM format needs:
    timestamp t_x t_y t_z q_x q_y q_z q_w
"""

import sys

def add_timestamps(input_file, output_file, time_step=1.0, start_time=0.0):
    """
    Add timestamps to each line of a 7-column pose file.
    
    Args:
        input_file: Input file with 7 columns (t_x t_y t_z q_x q_y q_z q_w)
        output_file: Output file with 8 columns (timestamp + pose)
        time_step: Time between consecutive frames
        start_time: Starting timestamp
    """
    with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
        for i, line in enumerate(f_in):
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            
            # Check if line has 7 values
            parts = line.split()
            if len(parts) != 7:
                print(f"Warning: Line {i+1} has {len(parts)} values (expected 7): {line}")
                continue
            
            # Add timestamp
            timestamp = start_time + i * time_step
            new_line = f"{timestamp:.6f} {line}\n"
            f_out.write(new_line)
    
    print(f"Converted {input_file} -> {output_file}")
    print(f"Added timestamps with time_step={time_step}s")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python add_timestamps.py <input_file> <output_file> [time_step] [start_time]")
        print("\nExample:")
        print("  python add_timestamps.py office0_delta.txt office0_delta_tum.txt 1.0 0.0")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    time_step = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    start_time = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    
    add_timestamps(input_file, output_file, time_step, start_time)