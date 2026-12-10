import unittest
from .design import CONFIGS,POLICIES,SCREEN_SEEDS,CONFIRM_SEEDS,settings,checkpoint_key,select
class DesignTests(unittest.TestCase):
    def rows(self):return [dict(config=c,policy=p,seed=s,split='VAL',conditional_len_fidelity=.9) for c in CONFIGS for p in POLICIES for s in SCREEN_SEEDS]
    def test_seeds(self):self.assertFalse(set(SCREEN_SEEDS)&set(CONFIRM_SEEDS))
    def test_tie(self):self.assertEqual(select(self.rows())[0]['config'],'baseline');self.assertEqual(select(self.rows())[0]['policy'],'loss')
    def test_winner(self):
        r=self.rows()
        for x in r:
            if x['config']=='lr2' and x['policy']=='fidelity':x['conditional_len_fidelity']=.95
        self.assertEqual(select(r)[0]['config'],'lr2');self.assertEqual(select(r)[0]['policy'],'fidelity')
    def test_reject_test_and_missing(self):
        r=self.rows();r[0]['split']='TEST'
        with self.assertRaises(AssertionError):select(r)
        with self.assertRaises(AssertionError):select(self.rows()[:-1])
    def test_keys(self):
        self.assertLess(checkpoint_key(.1,.8,2,'loss'),checkpoint_key(.2,.9,1,'loss'))
        self.assertLess(checkpoint_key(.2,.9,1,'fidelity'),checkpoint_key(.1,.8,2,'fidelity'))
        self.assertLess(checkpoint_key(.1,.9,2,'fidelity'),checkpoint_key(.2,.9,1,'fidelity'))
    def test_settings(self):
        b={'len_lr':.0005,'coeff_r1':.09,'num_epochs':2000};x=settings(b,'lr2_r1half');self.assertEqual(x,{'len_lr':.001,'coeff_r1':.045,'num_epochs':2000});self.assertEqual(b['len_lr'],.0005)
if __name__=='__main__':unittest.main()
