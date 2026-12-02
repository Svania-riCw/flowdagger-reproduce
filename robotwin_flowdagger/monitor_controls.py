"""Refresh control reports while the independent eight-GPU queue is running."""
import argparse
import time
import traceback
from pathlib import Path
from analyze_controls import analyze
from parallel_rounds import read


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output');args=parser.parse_args()
    output=Path(args.output)
    while True:
        state=read(output/'status.json')
        try:
            report=analyze(output,complete=state.get('stage')=='complete')
            print(state.get('stage'),report['evaluation_completed'],report['recoveries_completed'],flush=True)
        except Exception:
            traceback.print_exc()
        if state.get('stage') in {'complete','failed'}:return
        time.sleep(60)


if __name__=='__main__':main()
