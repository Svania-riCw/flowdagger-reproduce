"""Fresh stateful RoboTwin rollout and expert recovery from a persisted state."""
import argparse,copy,hashlib,json,os,pickle,random,subprocess,sys,time,types
from pathlib import Path
from multiprocessing.connection import Client
import numpy as np
ROOT=Path(__file__).resolve().parents[1];ROBO=ROOT.parent/'RoboTwin'
sys.path[:0]=[str(ROBO),str(ROBO/'scripts')]
from eval_policy_xpolicylab import load_task_args,class_decorator

def save_pickle(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:pickle.dump(obj,f,protocol=4)
    tmp.replace(path)

def rpc(conn,**data):
    conn.send(data);r=conn.recv()
    if not r['ok']:raise RuntimeError(r['error'])
    return r['result']

def obs_for_policy(obs,instruction):
    return dict(state=np.asarray(obs['joint_action']['vector'],np.float32),images={name:np.asarray(obs['observation'][cam]['rgb']).transpose(2,0,1).copy() for name,cam in [('cam_high','head_camera'),('cam_left_wrist','left_camera'),('cam_right_wrist','right_camera')]},prompt=instruction)

def snapshot(env):
    entities=[]
    for entity in [env.robot.left_entity,env.robot.right_entity]:
        joints=entity.get_active_joints()
        entities.append(dict(qpos=entity.get_qpos().copy(),qvel=entity.get_qvel().copy(),drive_pos=[j.get_drive_target().copy() for j in joints],drive_vel=[j.get_drive_velocity_target().copy() for j in joints]))
    return dict(physics=env.scene.physx_system.pack(),robots=entities,grippers=[env.robot.get_left_gripper_val(),env.robot.get_right_gripper_val()],np_rng=np.random.get_state(),py_rng=random.getstate(),take_action_cnt=env.take_action_cnt,eval_success=env.eval_success,time_s=env._eval_video_time,blocks=[b.get_pose() for b in (env.block1,env.block2,env.block3)])

def restore(env,state):
    env.scene.physx_system.unpack(state['physics'])
    for entity,r in zip([env.robot.left_entity,env.robot.right_entity],state['robots']):
        entity.set_qpos(r['qpos']);entity.set_qvel(r['qvel'])
        for joint,p,v in zip(entity.get_active_joints(),r['drive_pos'],r['drive_vel']):
            joint.set_drive_target(p);joint.set_drive_velocity_target(v)
    env.robot.left_gripper_val,env.robot.right_gripper_val=state['grippers']
    env.take_action_cnt=state['take_action_cnt'];env.eval_success=state['eval_success']
    np.random.set_state(state['np_rng']);random.setstate(state['py_rng'])
    env._update_render()
    block_error=max(float(np.max(np.abs(b.get_pose().p-p.p))) for b,p in zip((env.block1,env.block2,env.block3),state['blocks']))
    assert block_error<1e-5,block_error
    return block_error

def setup(seed,out):
    cfg,_=load_task_args(dict(task_name='blocks_ranking_rgb',task_config='demo_clean',policy_name='Pi_05',ckpt_name='flowdagger'))
    cfg['save_data']=False;cfg['eval_video_save_dir']=str(out);cfg['render_freq']=0
    env=class_decorator('blocks_ranking_rgb');env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**cfg)
    env.step_lim=1200
    env.set_instruction('Place the red, green, and blue blocks in a row from left to right.')
    return env

def video_start(env,file):
    camera=env.cameras.static_camera_list[env.cameras.static_camera_name.index('head_camera')]
    w,h=camera.width,camera.height
    process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate','10','-i','-','-pix_fmt','yuv420p','-vcodec','libx264','-crf','23',str(file)],stdin=subprocess.PIPE)
    env._set_eval_video_ffmpeg(process)

def outcome_video(directory, stem, success, complete=True):
    """Add a result-bearing filename without changing the native scoring input."""
    source=directory/(stem+'.mp4')
    label=('success' if success else 'failed') if complete else 'incomplete'
    target=directory/(stem+'_'+label+'.mp4')
    if source.exists() and not target.exists():os.link(source,target)

def array_digest(value):
    value=np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape,value.dtype.str)).encode()+value.tobytes()).hexdigest()

def audit_state(state):
    return dict(time_s=state['time_s'],step=state['take_action_cnt'],
                block_poses=[np.concatenate([b.p,b.q]).tolist() for b in state['blocks']],
                qpos=[np.asarray(r['qpos']).tolist() for r in state['robots']],
                qvel=[np.asarray(r['qvel']).tolist() for r in state['robots']],
                drive_pos=[[np.asarray(x).tolist() for x in r['drive_pos']] for r in state['robots']],
                grippers=[float(x) for x in state['grippers']])

def rollout(args,conn):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    env=setup(args.seed,out)
    replay_files=None
    if args.mode=='replay':
        replay_source=Path(args.source)
        replay_meta=json.loads((replay_source/'metadata.json').read_text())
        if replay_meta['seed']!=args.seed:raise ValueError('Replay scene seed mismatch')
        replay_files=sorted((replay_source/'chunks').glob('*.pkl'))
        env.step_lim=min(env.step_lim,replay_meta['steps'])
    else:
        rpc(conn,op='reset',seed=args.policy_seed)
        if args.latent:rpc(conn,op='load_latent',path=args.latent)
        if args.sft:rpc(conn,op='load_sft',path=args.sft)
    video_start(env,out/'fresh_rollout.mp4')
    metadata=dict(seed=args.seed,policy_seed=args.policy_seed,instruction=env.get_instruction(),max_time_s=args.max_time,source='fresh_on_policy',steps=0,chunks=0,latent_checkpoint=args.latent,sft_checkpoint=args.sft,completed_without_error=False)
    metadata.update(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),audit_enabled=args.audit)
    if replay_files is None:
        metadata['model_service']=rpc(conn,op='ping')
    if replay_files is not None:metadata.update(source='recorded_action_replay',replay_source=str(replay_source))
    audit=(out/'audit.jsonl').open('w') if args.audit else None
    chunks=[];steps=[];start=time.monotonic()
    try:
        while env._eval_video_time<args.max_time and env.take_action_cnt<env.step_lim and not env.eval_success:
            observation=obs_for_policy(env.get_obs(),env.get_instruction())
            if replay_files is None:result=rpc(conn,op='infer',obs=observation,adapted=bool(args.latent),sft=bool(args.sft))
            else:
                if len(chunks)>=len(replay_files):break
                with replay_files[len(chunks)].open('rb') as stream:recorded=pickle.load(stream)
                result={k:recorded[k] for k in ['actions','noise']}
            i=len(chunks)
            if audit:
                audit.write(json.dumps(dict(kind='chunk',index=i,step=env.take_action_cnt,
                    obs_state_sha256=array_digest(observation['state']),
                    images_sha256={k:array_digest(v) for k,v in observation['images'].items()},
                    prompt_sha256=hashlib.sha256(observation['prompt'].encode()).hexdigest(),
                    actions_sha256=array_digest(result['actions']),noise_sha256=array_digest(result['noise'])))+'\n')
                audit.flush()
            save_pickle(out/'chunks'/f'{i:06d}.pkl',dict(obs=observation,**result,time_s=env._eval_video_time))
            chunks.append(dict(index=i,time_s=env._eval_video_time,step=env.take_action_cnt))
            for k,action in enumerate(result['actions']):
                state=snapshot(env)
                if audit:audit.write(json.dumps(dict(kind='state',**audit_state(state)))+'\n')
                index=env.take_action_cnt
                save_pickle(out/'states'/f'{index:06d}.pkl',state)
                steps.append(dict(step=index,time_s=env._eval_video_time,chunk=i,chunk_offset=k,action=np.asarray(action).tolist()))
                env.take_action(action,action_type='qpos')
                if env._eval_video_time>=args.max_time or env.eval_success or env.take_action_cnt>=env.step_lim:break
            print(json.dumps(dict(stage='rollout',sim_time=round(env._eval_video_time,3),step=env.take_action_cnt,success=env.eval_success)),flush=True)
    except BaseException:
        import traceback
        metadata['error']=traceback.format_exc()
        raise
    else:
        metadata['completed_without_error']=True
    finally:
        metadata.update(steps=env.take_action_cnt,chunks=len(chunks),sim_time_s=env._eval_video_time,success=bool(env.check_success()),elapsed_s=time.monotonic()-start)
        if audit:
            audit.write(json.dumps(dict(kind='final',success=metadata['success'],**audit_state(snapshot(env))))+'\n')
            audit.close()
        env._del_eval_video_ffmpeg();env.close_env()
        (out/'steps.json').write_text(json.dumps(steps)+'\n')
        (out/'chunks.json').write_text(json.dumps(chunks)+'\n')
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        outcome_video(out,'fresh_rollout',metadata['success'],metadata['completed_without_error'])
    print('ROLLOUT_COMPLETE',json.dumps(metadata),flush=True)

def recover(args,conn):
    source=Path(args.source);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((source/'metadata.json').read_text())
    steps=json.loads((source/'steps.json').read_text())
    eligible=[s for s in steps if s['time_s']<=args.intervene_time]
    if not eligible:raise ValueError('No saved state at requested intervention time')
    selected=eligible[-1]
    with (source/'states'/f'{selected["step"]:06d}.pkl').open('rb') as f:state=pickle.load(f)
    env=setup(metadata['seed'],out)
    restore_error=restore(env,state)
    video_start(env,out/'intervention_rollout.mp4')
    record=dict(source=str(source),selected=selected,requested_intervene_s=args.intervene_time,state_restore_error=restore_error,expert='robotwin_scripted_recovery',success=False,samples=0,state_timing='pre-command drive state and pre-transition RGB')
    record['expert_variant']=args.expert_variant
    actors=[env.block1,env.block2,env.block3]
    initial_positions=np.stack([a.get_pose().p.copy() for a in actors])
    record['initial_block_positions']=initial_positions.tolist()
    record['already_successful_at_restore']=bool(env.check_success())
    observations=[];actions=[];teacher_steps=0
    previous_drive_state=np.asarray(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState(),np.float32)
    real_step=env.scene.step
    def instrumented_step():
        nonlocal teacher_steps,previous_drive_state
        # Teacher targets are recorded before the transition they command.
        command=np.asarray(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState(),np.float32)
        if teacher_steps%15==0:
            observation=obs_for_policy(env.get_obs(),env.get_instruction())
            # Commands have been issued but not simulated. Camera state is still
            # pre-transition; restore the pre-command drive state as proprioception.
            observation['state']=previous_drive_state.copy()
            observations.append(observation)
            actions.append(command.copy())
        real_step()
        if env._eval_video_time+env.scene.get_timestep()+1e-9 >= env._eval_video_frame_count*env._eval_video_period:
            env._update_render()
        env._step_eval_video();teacher_steps+=1
        previous_drive_state=command.copy()
        if teacher_steps%500==0:print(json.dumps(dict(stage='expert',physics_steps=teacher_steps,samples=len(actions))),flush=True)
    env.scene.step=instrumented_step
    try:
        # Release any held object, lift clear, then replan from actual object poses.
        env.together_open_gripper()
        env.move(env.move_by_displacement(arm_tag='left',z=0.10),env.move_by_displacement(arm_tag='right',z=0.10))
        if args.expert_variant=='all':env.play_once()
        else:
            from recovery_control import preserved_prefix
            positions=[a.get_pose().p for a in actors]
            velocities=[]
            for actor in actors:
                components=actor.actor.get_components()
                body=next((c for c in components if hasattr(c,'linear_velocity')),None)
                velocities.append(np.asarray(body.linear_velocity) if body is not None else np.full(3,np.inf))
            centers=[p[2] for p in initial_positions]
            prefix,targets=preserved_prefix(positions,velocities,env.block1_target_pose[1],centers)
            if prefix==0:targets=[list(t[:2]) for t in [env.block1_target_pose,env.block2_target_pose,env.block3_target_pose]]
            if env.check_success():prefix=3
            record.update(preserved_prefix=prefix,planned_target_xy=targets,
                          prefix_rule='stable red prefix; optional green aligned within 2cm; relative x gaps 5.5-12cm; bounds fixed before run')
            env.last_gripper=None
            for i,actor in enumerate(actors):
                if i<prefix:continue
                old_target=[env.block1_target_pose,env.block2_target_pose,env.block3_target_pose][i]
                target=list(old_target);target[:2]=targets[i]
                env.pick_and_place_block(actor,target)
        record['success']=bool(env.plan_success and env.check_success())
    except Exception:
        import traceback
        record['error']=traceback.format_exc();print(record['error'],flush=True)
    finally:
        env.scene.step=real_step
        env._del_eval_video_ffmpeg()
        save_pickle(out/'trajectory.pkl',dict(observations=observations,actions=np.asarray(actions),physics_steps=teacher_steps,control_sample_period_s=15*env.scene.get_timestep(),instruction=env.get_instruction()))
        record.update(samples=len(actions),physics_steps=teacher_steps)
        final_positions=np.stack([a.get_pose().p.copy() for a in actors])
        record['final_block_positions']=final_positions.tolist()
        record['block_displacement_m']=np.linalg.norm(final_positions-initial_positions,axis=1).tolist()
        (out/'metadata.json').write_text(json.dumps(record,indent=2)+'\n')
        env.close_env()
        outcome_video(out,'intervention_rollout',record['success'],'error' not in record)
    print('RECOVERY_COMPLETE',json.dumps(record),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['rollout','recover','replay']);p.add_argument('--socket',default=str(ROOT/'model.sock'));p.add_argument('--seed',type=int,default=100000);p.add_argument('--policy-seed',type=int,default=42);p.add_argument('--max-time',type=float,default=80);p.add_argument('--latent',default=None);p.add_argument('--sft',default=None);p.add_argument('--output',required=True);p.add_argument('--source');p.add_argument('--intervene-time',type=float);p.add_argument('--audit',action='store_true');p.add_argument('--expert-variant',choices=['all','preserve_prefix'],default='all')
    args=p.parse_args()
    if args.mode=='recover':
        recover(args,None);return
    if args.mode=='replay':
        rollout(args,None);return
    with Client(args.socket,family='AF_UNIX',authkey=b'local-flowdagger') as conn:
        print('MODEL',rpc(conn,op='ping'),flush=True)
        if args.mode=='rollout':rollout(args,conn)
        else:recover(args,conn)
if __name__=='__main__':main()
