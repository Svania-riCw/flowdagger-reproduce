import argparse,json
from pathlib import Path
from multiprocessing.connection import Client
p=argparse.ArgumentParser();p.add_argument('request');a=p.parse_args()
root=Path(__file__).resolve().parents[1]
with Client(str(root/'model.sock'),family='AF_UNIX',authkey=b'local-flowdagger') as c:
    c.send(json.loads(a.request));r=c.recv()
    if not r['ok']:raise RuntimeError(r['error'])
    print(json.dumps(r['result'],default=lambda x:x.tolist(),indent=2))
