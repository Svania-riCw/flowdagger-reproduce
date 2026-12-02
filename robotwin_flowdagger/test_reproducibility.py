import json
from pathlib import Path
import tempfile
import unittest

from analyze_reproducibility import Audits, compare, wilson


class AuditComparisonTest(unittest.TestCase):
    def test_same_success_does_not_hide_trajectory_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            chunk=dict(kind='chunk',index=0,step=0,obs_state_sha256='a',images_sha256={'camera':'a'},
                       prompt_sha256='a',noise_sha256='a',actions_sha256='a')
            state=dict(kind='state',step=0,time_s=0.,block_poses=[[0.,0.,0.,1.,0.,0.,0.]]*3,
                       qpos=[[0.],[0.]],qvel=[[0.],[0.]],drive_pos=[[[0.]],[[0.]]],grippers=[1.,1.])
            for name in ['a','b']:
                directory=root/name;directory.mkdir()
                (directory/'audit.jsonl').write_text(json.dumps(chunk)+'\n'+json.dumps(state)+'\n')
            def record(name):
                return dict(id=name,output=str(root/name),stage='repeat',method='frozen',environment_seed=1,
                            policy_seed=42,success=True,steps=1)
            exact=compare(record('a'),record('b'),Audits())
            self.assertTrue(exact['trajectory_exact'])
            changed=dict(chunk,actions_sha256='b')
            (root/'b/audit.jsonl').write_text(json.dumps(changed)+'\n'+json.dumps(state)+'\n')
            different=compare(record('a'),record('b'),Audits())
            self.assertTrue(different['outcome_equal'])
            self.assertFalse(different['trajectory_exact'])
            self.assertTrue(different['initial_observation_exact'])
            self.assertEqual(different['first_chunk_difference']['fields'],['actions_sha256'])

    def test_zero_observed_errors_has_nonzero_uncertainty(self):
        lo,hi=wilson(0,25)
        self.assertAlmostEqual(lo,0.)
        self.assertGreater(hi,.10)
        self.assertLess(hi,.2)


if __name__=='__main__':unittest.main()
