"""Drain existing rollout children before restarting a scheduler with new code."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from parallel_rounds import ROOT,MODEL_PYTHON,atomic,read


def proc(pid):
    directory=Path('/proc')/str(pid)
    try:
        fields=dict(line.split(':',1) for line in (directory/'status').read_text().splitlines() if ':' in line)
        return dict(pid=pid,ppid=int(fields['PPid']),state=fields['State'].strip(),command=(directory/'cmdline').read_bytes().replace(b'\0',b' ').decode())
    except FileNotFoundError:return None


def children(pid):
    found=[]
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            p=proc(int(path.name))
            if p and p['ppid']==pid:found.append(p)
    return found


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output).resolve();status=out/'scheduler_restart.json'
    def report(stage,**extra):atomic(status,dict(updated_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),stage=stage,old_pid=args.pid,**extra))
    try:
        original=proc(args.pid)
        if not original or 'controls_queue.py' not in original['command'] or str(out) not in original['command']:raise RuntimeError('Unexpected scheduler PID')
        existing=children(args.pid)
        if any('collect.py' not in c['command'] for c in existing if not c['state'].startswith('Z')):raise RuntimeError('Unexpected non-rollout children; cannot drain this phase')
        os.kill(args.pid,signal.SIGSTOP)
        # All scheduler threads stop, so no additional jobs can be dispatched.
        while True:
            pending=[c for c in children(args.pid) if not c['state'].startswith('Z')]
            report('draining_active_rollouts',remaining_children=pending,remaining_count=len(pending),note='Rollout subprocesses continue; completed metadata will be reused on resume.')
            if not pending:break
            time.sleep(15)
        os.kill(args.pid,signal.SIGTERM)
        try:os.kill(args.pid,signal.SIGCONT)
        except ProcessLookupError:pass
        deadline=time.monotonic()+30
        while proc(args.pid) and not proc(args.pid)['state'].startswith('Z'):
            if time.monotonic()>deadline:raise RuntimeError('Old scheduler did not exit')
            time.sleep(.2)
        with (out/'queue.log').open('a') as stream:
            stream.write('\nSCHEDULER_RESTART_AFTER_DRAIN '+time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())+'\n');stream.flush()
            child=subprocess.Popen([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/controls_queue.py'),'--output',str(out)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        (out/'queue.pid').write_text(str(child.pid)+'\n')
        report('restarted',new_pid=child.pid,note='Original completed tasks and drained metadata reused; revised stage order is active.')
        print('RESTARTED',child.pid,flush=True)
    except Exception:
        report('restart_failed',error=traceback.format_exc());raise


if __name__=='__main__':main()
