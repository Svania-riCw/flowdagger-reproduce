"""Authorized checkpoint-safe GraspVLA stop followed by FlowDAgger queue resume."""
import argparse,fcntl,json,os,re,signal,struct,subprocess,threading,time,traceback
from pathlib import Path
from parallel_rounds import ROOT,MODEL_PYTHON,atomic,read,sha
from compare_protocols import service_provenance


def utc():return time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())

def process(pid):
    path=Path('/proc')/str(pid)
    try:
        raw=(path/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
        return dict(pid=pid,ppid=int(fields[1]),start_ticks=fields[19],state=fields[0],args=(path/'cmdline').read_bytes().split(b'\0'))
    except FileNotFoundError:return None

def same(pid,start):
    p=process(pid);return bool(p and p['start_ticks']==start and p['state']!='Z')

def descendants(root):
    processes={}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            p=process(int(path.name))
            if p:processes[p['pid']]=p
    selected={root};changed=True
    while changed:
        added={pid for pid,p in processes.items() if p['ppid'] in selected}-selected
        changed=bool(added);selected.update(added)
    return {pid:processes[pid]['start_ticks'] for pid in selected if pid in processes}

def latest_step(log):
    with Path(log).open('rb') as stream:
        stream.seek(0,2);stream.seek(max(0,stream.tell()-100000));text=stream.read().decode(errors='replace')
    found=re.findall(r'(\d+)/2000000\s*\[',text)
    return int(found[-1]) if found else None

def checkpoint_signature(directory,target):
    d=Path(directory)
    names=['model.safetensors','pytorch_model_fsdp.bin','optimizer.bin','scheduler.pt','trainer_state.json','training_args.bin']+[f'rng_state_{i}.pth' for i in range(8)]
    try:
        if read(d/'trainer_state.json')['global_step']!=target:return None
        if any(not (d/name).is_file() or (d/name).stat().st_size==0 for name in names):return None
        # Header offsets verify the safetensors model is not a truncated write.
        with (d/'model.safetensors').open('rb') as stream:
            length=struct.unpack('<Q',stream.read(8))[0]
            if length>100000000:return None
            header=json.loads(stream.read(length))
        extent=max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__')
        if (d/'model.safetensors').stat().st_size!=8+length+extent:return None
        return {name:[(d/name).stat().st_size,(d/name).stat().st_mtime_ns] for name in names}
    except (OSError,ValueError,KeyError,struct.error):return None

class Handoff:
    def __init__(self,output):
        self.out=Path(output);self.plan=read(self.out/'plan.json');self.children=[];self.phase='initializing'
    def status(self,stage,**kw):
        self.phase=stage;atomic(self.out/'status.json',dict(updated_utc=utc(),stage=stage,**kw))
        print(utc(),stage,json.dumps(kw),flush=True)
    def stop_training(self):
        root=self.plan['training_pid'];start=self.plan['training_start_ticks']
        if not same(root,start):raise RuntimeError('Original authorized training process has exited or changed; not stopping a replacement')
        ids=descendants(root);atomic(self.out/'training_processes_before_stop.json',ids)
        self.status('stopping_training',checkpoint=self.plan['checkpoint'],tracked_processes=len(ids))
        os.kill(root,signal.SIGINT)
        for _ in range(12):
            if not any(same(int(pid),stamp) for pid,stamp in ids.items()):break
            time.sleep(5)
        remaining={int(pid):stamp for pid,stamp in ids.items() if same(int(pid),stamp)}
        for pid in remaining:os.kill(pid,signal.SIGTERM)
        for _ in range(6):
            if not any(same(pid,stamp) for pid,stamp in remaining.items()):break
            time.sleep(5)
        for pid,stamp in remaining.items():
            if same(pid,stamp):os.kill(pid,signal.SIGKILL)
        atomic(self.out/'training_stopped.json',dict(utc=utc(),checkpoint=self.plan['checkpoint'],processes=ids))
    def launch(self,command,log,env=None):
        with Path(log).open('a') as stream:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        self.children.append(dict(pid=p.pid,command=command,log=str(log)));atomic(self.out/'launched_processes.json',self.children)
        return p
    def ping(self,socket):
        code="import sys;sys.path.insert(0,'robotwin_flowdagger');from parallel_rounds import rpc;print(__import__('json').dumps(rpc(sys.argv[1],op='ping')))"
        try:
            r=subprocess.run([MODEL_PYTHON,'-c',code,socket],cwd=ROOT,capture_output=True,text=True,timeout=15)
            return json.loads(r.stdout) if r.returncode==0 else None
        except (subprocess.TimeoutExpired,ValueError):return None
    def resume(self):
        # Wait for all cards to be released; do not stop unrelated jobs.
        self.status('waiting_for_free_gpus')
        for _ in range(120):
            output=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
            free=[int(x.strip()) for x in output.splitlines()]
            if len(free)==8 and min(free)>75000:break
            time.sleep(15)
        else:raise RuntimeError('GPUs not released within 30 minutes; refusing resource overlap')
        # Save the former pause record; this user's conditional resume supersedes it.
        paused=ROOT/'USER_PAUSED.json'
        if paused.exists():atomic(self.out/'prior_pause.json',read(paused))
        atomic(paused,dict(auto_resume_allowed=True,resumed_by=self.plan.get('resume_reason','Explicit user instruction: after GraspVLA step20000 checkpoint, resume queued experiments.'),resumed_utc=utc(),handoff=str(self.out)))
        self.status('starting_model_services')
        prefix=self.plan.get('server_socket_prefix')
        def fixed_socket(gpu):return prefix+f'_fixed{gpu}.sock' if prefix else str(ROOT/f'parallel_runtime/repro_gpu{gpu}.sock')
        def legacy_socket(gpu):return prefix+f'_legacy{gpu}.sock' if prefix else str(ROOT/f'parallel_runtime/freshlegacy_20261122_gpu{gpu}.sock')
        servers=[]
        for gpu in range(8):
            env=dict(os.environ,FLOWDAGGER_MODEL_GPU=str(gpu),FLOWDAGGER_MODEL_MEM_FRACTION='.20',FLOWDAGGER_SOCKET=fixed_socket(gpu),FLOWDAGGER_SERVER_LOG=str(self.out/f'fixed_gpu{gpu}.server.log'));env.pop('XLA_FLAGS',None)
            proc=self.launch(['bash',str(ROOT/'robotwin_flowdagger/run_reproducible_server.sh')],self.out/f'fixed_gpu{gpu}.launcher.log',env)
            servers.append((proc,fixed_socket(gpu),'--xla_gpu_autotune_level=0'))
        for gpu in [1,2,3]:
            socket=legacy_socket(gpu)
            env=dict(os.environ,FLOWDAGGER_MODEL_GPU=str(gpu),FLOWDAGGER_MODEL_MEM_FRACTION='.20',FLOWDAGGER_SOCKET=socket,FLOWDAGGER_SERVER_LOG=str(self.out/f'legacy_gpu{gpu}.server.log'));env.pop('XLA_FLAGS',None)
            proc=self.launch(['bash',str(ROOT/'robotwin_flowdagger/run_server.sh')],self.out/f'legacy_gpu{gpu}.launcher.log',env)
            servers.append((proc,socket,''))
        deadline=time.monotonic()+2400;pending=list(servers);provenance={}
        while pending and time.monotonic()<deadline:
            rest=[]
            for proc,socket,flags in pending:
                if proc.poll() is not None:raise RuntimeError(f'Model launcher exited: {socket}')
                ping=self.ping(socket) if Path(socket).exists() else None
                if ping and ping.get('xla_flags')==flags:provenance[socket]=service_provenance(socket,ping=False)
                else:rest.append((proc,socket,flags))
            pending=rest
            self.status('waiting_for_model_services',ready=len(servers)-len(pending),total=len(servers))
            if pending:time.sleep(10)
        if pending:raise RuntimeError('Model services startup timeout')
        old=read(ROOT/'artifacts/protocol_crossover_old50_20261121/plan.json');new=self.out/'protocol_crossover_fresh_compile';new.mkdir(exist_ok=True)
        # A new complete four-condition cohort. Never reuse the interrupted38.
        plan=dict(old);plan.update(created_utc=utc(),cohort='fresh_compilation_after_original_services_exited',services=provenance,
            historical_reference_plan=str(ROOT/'artifacts/protocol_crossover_old50_20261121/plan.json'),historical_compiled_instances_preserved=False,
            legacy_instance_policy='Fresh independent legacy compilation; compare against history separately, never claim original instance reuse.')
        jobs=[]
        for job in old['jobs']:
            j=dict(job)
            j['socket']=legacy_socket(j['model_gpu']) if j['protocol']=='legacy' else fixed_socket(j['model_gpu'])
            jobs.append(j)
        plan['jobs']=jobs;plan['limits']=old['limits']+['Original legacy process instances no longer exist; this cohort uses fresh compiles. Interrupted38 remain in original directory and are not merged.']
        plan['limits']=[s for s in plan['limits'] if s!='Legacy compiled instances remain fixed, not a sample of arbitrary autotune recompiles.']
        atomic(new/'plan.json',plan)
        controls=ROOT/'artifacts/controls_20261121';revision=read(controls/'queue_revision.json');atomic(self.out/'prior_queue_revision.json',revision)
        revision.update(protocol_crossover_before_recovery=str(new),updated_utc=utc(),fresh_compilation_cohort=True,old_crossover_preserved=True)
        if prefix:
            revision.update(worker_override=[dict(gpu=g,socket=fixed_socket(g)) for g in range(8)],runtime_hostname=__import__('socket').gethostname(),migration=str(self.out))
        atomic(controls/'queue_revision.json',revision)
        for d in [controls,new]:
            error=d/'error.json'
            if error.exists():atomic(self.out/(d.name+'_previous_error.json'),read(error));error.rename(d/'error.before_handoff_20261122.json')
        scheduler=self.launch([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/controls_queue.py'),'--output',str(controls)],controls/'queue.log')
        (controls/'queue.pid').write_text(str(scheduler.pid)+'\n')
        self.launch([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/monitor_controls.py'),str(controls)],controls/'report_monitor.log')
        time.sleep(5)
        if scheduler.poll() is not None:raise RuntimeError('Resumed scheduler exited immediately; inspect queue.log')
        atomic(self.out/'resume_complete.json',dict(utc=utc(),scheduler_pid=scheduler.pid,crossover=str(new)))
        self.status('queue_resumed',scheduler_pid=scheduler.pid,crossover=str(new),preserved_prior_evaluations=1000)
    def run(self):
        lock=(self.out/'handoff.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            stable=None;since=None
            while True:
                if (self.out/'CANCEL').exists():self.status('cancelled');return
                if not same(self.plan['training_pid'],self.plan['training_start_ticks']):raise RuntimeError('Training exited before verified handoff checkpoint; no unrelated replacement stopped')
                step=latest_step(self.plan['training_log']);sig=checkpoint_signature(self.plan['checkpoint'],20000)
                if sig and sig==stable:
                    if since is not None and time.monotonic()-since>=10 and step is not None and step>20000:
                        atomic(self.out/'checkpoint_verified.json',dict(utc=utc(),global_step=20000,observed_training_step=step,files=sig))
                        break
                else:stable=sig;since=time.monotonic() if sig else None
                self.status('monitoring_training',current_step=step,target_step=20000,checkpoint_files_complete=bool(sig))
                time.sleep(5 if step and step>=19990 else 30)
            self.stop_training();self.resume()
        except BaseException:
            self.status('failed',error=traceback.format_exc())
            # These are exclusively this handoff's children, each in a new session.
            for child in self.children:
                p=process(child['pid'])
                if p and p['state']!='Z':
                    try:os.killpg(child['pid'],signal.SIGTERM)
                    except ProcessLookupError:pass
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();Handoff(args.output).run()
