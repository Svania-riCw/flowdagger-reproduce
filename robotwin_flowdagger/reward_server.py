"""Keep the official single-GPU FLORA dense engine loaded across episodes."""
import argparse
import json
from multiprocessing.connection import Listener
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
FLORA = ROOT.parent / 'Flora-source'
sys.path.insert(0, str(FLORA))

from rewarder.batch_utils import core
from rewarder.batch_utils.dense_reward import summarize
from rewarder.batch_utils.engine import COLLAGE_VIDEO_SIZE, load_llm, load_processor, render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    args = parser.parse_args()
    model = str(FLORA / 'cache/huggingface/hub/models--nvidia--Flora-Rewarder/snapshots/a58b675874982043ba3e6c2e9d006bc74a7efce4')
    processor = load_processor(model)
    engine_args = argparse.Namespace(tensor_parallel_size=1, gpu_memory_utilization=.88,
                                     max_num_seqs=8, seed=0)
    llm = load_llm(model, engine_args, max_model_len=16384,
                   mm_processor_kwargs={'do_sample_frames': False, 'size': COLLAGE_VIDEO_SIZE})
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    params = SamplingParams(temperature=0., max_tokens=core.DENSE_MAX_TOKENS,
                            structured_outputs=StructuredOutputsParams(regex=core.dense_regex()))
    socket = Path(args.socket)
    if socket.exists():
        socket.unlink()
    with Listener(str(socket), family='AF_UNIX', authkey=b'local-flowdagger') as listener:
        print('REWARD_SERVER_READY', flush=True)
        while True:
            try:
                conn = listener.accept()
            except (EOFError, OSError):
                continue
            with conn:
                collage = None
                try:
                    request = conn.recv()
                    if request['op'] == 'ping':
                        conn.send({'ok': True, 'result': {'ready': True}})
                        continue
                    job = request['job']
                    collage = core.Collage(job['videos'])
                    windows = core.dense_windows(collage.num_frames, collage.fps)
                    # Same read/prompt preflight as official --dry-run, before generate.
                    first_prompt = render(processor, core.dense_messages(job['task'], windows[0]), thinking=False)
                    preflight = dict(id=job['id'], num_frames=collage.num_frames,
                                     fps=collage.fps, windows=len(windows), first_prompt=first_prompt)
                    preflight_path = Path(request['preflight'])
                    preflight_path.write_text(json.dumps(preflight, indent=2) + '\n')
                    collage.frames(sorted({i for w in windows for i in w.frame_indices}))
                    texts = []
                    for start in range(0, len(windows), 8):
                        batch = windows[start:start + 8]
                        inputs = [dict(prompt=render(processor, core.dense_messages(job['task'], w), thinking=False),
                                       multi_modal_data={'video': (collage.frames(w.frame_indices),
                                           core.video_metadata(w.frame_indices, collage.fps, collage.num_frames))},
                                       mm_processor_kwargs={'do_sample_frames': False}) for w in batch]
                        texts.extend(o.outputs[0].text for o in llm.generate(inputs, params, use_tqdm=False))
                    answers = [core.parse_dense(t) for t in texts]
                    result = summarize(job, collage, windows, answers, texts, core.DENSE_TAIL_TRIM_S, True)
                    conn.send({'ok': True, 'result': result})
                    print(json.dumps(dict(id=job['id'], clips=len(windows), invalid_clips=result['invalid_clips'])), flush=True)
                except Exception:
                    error = traceback.format_exc()
                    print(error, flush=True)
                    try:
                        conn.send({'ok': False, 'error': error})
                    except OSError:
                        pass
                finally:
                    if collage is not None:
                        collage.release()


if __name__ == '__main__':
    main()
