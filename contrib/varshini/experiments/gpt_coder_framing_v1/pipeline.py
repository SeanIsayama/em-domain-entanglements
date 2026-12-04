"""Run the explicitly authorized pipeline; calling this file makes paid API requests."""
import argparse
import subprocess
import sys
from common import HERE


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['run']); p.parse_args()
    def command(*args):
        subprocess.run([sys.executable, '-u', *map(str, args)], cwd=HERE, check=True)
    command(HERE / 'prepare.py', 'prepare')
    command(HERE / 'run.py', 'run', '--stage', 'inference')
    command(HERE / 'run.py', 'run', '--stage', 'recognition')
    command(HERE / 'prepare.py', 'prepare-judgments')
    command(HERE / 'run.py', 'run', '--stage', 'attribution')
    command(HERE / 'report.py')
