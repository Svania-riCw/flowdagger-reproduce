"""Exercise checkpoint barriers and completed-prefix resume without a simulator."""
import concurrent.futures
import tempfile
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

import parallel_rounds as scheduler


class RoundBarrierTest(unittest.TestCase):
    def exercise(self, completed):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            output = root / 'artifacts'
            output.mkdir()
            checkpoint = root / 'initial.pkl'
            checkpoint.write_bytes(b'initial')
            seeds = list(range(10))
            scheduler.atomic(output / 'progress.json', dict(
                episodes=[dict(seed=s) for s in seeds[:completed]], successful_autonomous=[],
                recoveries=[], latent_checkpoint=str(checkpoint)))
            config = dict(output=str(output), policy_workers=[], reward_workers=[], seeds=seeds, round_size=5)
            active = set()
            calls = []
            lock = threading.Lock()
            maximum = [0]
            with patch.object(scheduler, 'ROOT', root):
                experiment = scheduler.Experiment(config)

                def episode(seed, latent, end):
                    with lock:
                        active.add(seed)
                        maximum[0] = max(maximum[0], len(active))
                    original = scheduler.sha(latent)
                    time.sleep(.03)
                    self.assertEqual(scheduler.sha(latent), original)
                    with lock:
                        active.remove(seed)
                        calls.append(seed)
                    return dict(seed=seed)

                def train(end, latent, batch):
                    self.assertFalse(active)
                    self.assertTrue(set(batch) <= {r['seed'] for r in experiment.state['episodes']})
                    next_checkpoint = root / f'head_{end}.pkl'
                    next_checkpoint.write_bytes(str(end).encode())
                    experiment.state['latent_checkpoint'] = str(next_checkpoint)

                experiment.episode = episode
                experiment.train_round = train
                experiment.adapt()
                self.assertEqual(sorted(calls), seeds[completed:])
                self.assertEqual(len({r['seed'] for r in experiment.state['episodes']}), 10)
                self.assertEqual(maximum[0], 3)

    def test_three_lanes_and_round_barrier(self):
        self.exercise(0)

    def test_resume_completed_prefix(self):
        self.exercise(4)


if __name__ == '__main__':
    unittest.main()
