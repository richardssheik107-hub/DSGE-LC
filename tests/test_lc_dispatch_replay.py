from collections import Counter
from pathlib import Path
import unittest
from scripts.lc_evidence.dispatch_replay import plan


class ReplayTest(unittest.TestCase):
    def test_all_registered_invocations(self):
        commands=list(plan(Path('base'),Path('out')))
        labels=Counter(k for k,_ in commands)
        self.assertEqual(labels['solve605'],160)
        self.assertEqual(labels['guard_solve'],64)
        self.assertEqual(labels['opening'],32)
        self.assertEqual(labels['market605'],28)
        self.assertEqual(labels['hull'],4)
        self.assertEqual(labels['depth'],32)
        self.assertEqual(labels['long'],28)
        self.assertEqual(labels['roll'],32)
        self.assertEqual(labels['seed'],4)
        self.assertEqual(len(set((k,tuple(a)) for k,a in commands)),len(commands))
        for i,(k,a) in enumerate(commands):
            if a[-1]=='run':
                self.assertEqual(commands[i+1],(k,a[:-1]+['verify']))
