import unittest
from recovery_control import preserved_prefix


class PrefixTest(unittest.TestCase):
    def test_red_green_already_aligned(self):
        prefix,targets=preserved_prefix([[-.1,-.05,.765],[-.015,-.05,.765],[.2,.03,.765]],[[0,0,0]]*3,-.15,[.765]*3)
        self.assertEqual(prefix,2)
        self.assertAlmostEqual(targets[2][0],.07)

    def test_moving_red_not_preserved(self):
        prefix,_=preserved_prefix([[-.1,-.05,.765],[-.015,-.05,.765],[.2,.03,.765]],[[.1,0,0],[0,0,0],[0,0,0]],-.15,[.765]*3)
        self.assertEqual(prefix,0)

    def test_red_only(self):
        prefix,_=preserved_prefix([[-.1,-.05,.765],[.15,.03,.765],[.2,.03,.765]],[[0,0,0]]*3,-.15,[.765]*3)
        self.assertEqual(prefix,1)


if __name__=='__main__':unittest.main()
