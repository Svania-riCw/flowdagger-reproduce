import os,signal,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
pid=1109413
start=time.monotonic()
while True:
    marker=root/'artifacts/adaptation_seed42/precollect_complete.json'
    log=root/'precollect.log'
    failed=log.exists() and 'Traceback (most recent call last)' in log.read_text(errors='replace')
    if marker.exists() or failed or time.monotonic()-start>7200:break
    time.sleep(15)
try:
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    if b'robotwin_flowdagger/model_server.py' in cmd and str(root/'precollect.sock').encode() in cmd:
        os.kill(pid,signal.SIGTERM)
        print(f'Stopped this experiment precollect server PID {pid}',flush=True)
except FileNotFoundError:pass
