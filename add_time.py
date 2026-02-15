#!/usr/bin/env python3
"""
Add timestamps to existing trajectory file that's missing them.

Usage:
    python add_timestamps.py input.txt output.txt --fps 30
"""

import argparse


def add_timestamps(input_file: str, output_file: str, fps: float = 30.0):
    """Add timestamps to trajectory file."""
    timestamp_step = 1.0 / fps
    
    print(f"Adding timestamps to: {input_file}")
    print(f"Frame rate: {fps} fps (step: {timestamp_step:.6f}s)")
    print(f"Output to: {output_file}")
    
    line_count = 0
    with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
        for i, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            timestamp = i * timestamp_step
            fout.write(f"{timestamp:.6f} {line}\n")
            line_count = i + 1
    
    print(f"✓ Done! Processed {line_count} frames")
    print(f"\nYou can now use:")
    print(f"  evo_ape tum {output_file} groundtruth.txt -pa --plot_mode xyz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Add timestamps to trajectory')
    parser.add_argument('input', help='Input file (without timestamps)')
    parser.add_argument('output', help='Output file (with timestamps)')
    parser.add_argument('--fps', type=float, default=30.0, help='Frame rate')
    args = parser.parse_args()
    add_timestamps(args.input, args.output, args.fps)