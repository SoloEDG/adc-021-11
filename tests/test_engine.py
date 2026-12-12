import unittest,os,tempfile
from pathlib import Path
import numpy as np
from contrastive.pairs import Pair,Registry,synthetic
from contrastive.schedule import batches,shard
from contrastive.towers import initialize,encode,pullback
from contrastive.objective import anchor_loss
from contrastive.gradients import collect,owned
from contrastive.state import State,commit
from contrastive.engine import Trainer,reference,reference_sharded
from contrastive.checkpoint import save,load

class Core(unittest.TestCase):
 def test_registry_identity(self):
  a=synthetic(2,3,4)[0];r=Registry();self.assertTrue(r.add(a));self.assertFalse(r.add(a));self.assertEqual(len(r),1)
  with self.assertRaises(ValueError):r.add(Pair(a.occurrence,a.left_id,a.right_id,tuple(x+1 for x in a.left),a.right))
 def test_shared_entity_is_not_retransmission(self):
  a=synthetic(1,3,4)[0];r=Registry();r.add(a);r.add(Pair('other',a.left_id,'new',a.left,a.right));self.assertEqual(len(r),2)
 def test_invalid_data(self):
  with self.assertRaises(ValueError):Registry().add(Pair('x','i','t',(float('nan'),),(1.,)))
 def test_shards_and_tail(self):
  self.assertEqual([len(x) for x in shard(list(range(5)),[0,2,3])],[0,2,3])
  self.assertEqual(list(batches(list(range(5)),3)),[[0,1,2],[3,4]])
  with self.assertRaises(ValueError):shard([1,2],[1])
 def test_tower_finite_difference(self):
  p=initialize(3,4,5,2);x=np.array([[.2,.3,.7]]);y,c=encode(x,p,'left');g=np.array([[.2,-.4]])
  analytic=pullback(g,c,p,'left')
  for name in analytic:
   for idx in np.ndindex(p[name].shape):
    old=p[name][idx];p[name][idx]=old+1e-6;yp=encode(x,p,'left')[0];p[name][idx]=old-1e-6;ym=encode(x,p,'left')[0];p[name][idx]=old
    self.assertAlmostEqual(analytic[name][idx],float(((yp-ym)*g).sum()/2e-6),places=7)
 def test_objective_finite_difference(self):
  rng=np.random.default_rng(4);a=rng.normal(size=(3,2));b=rng.normal(size=(3,2));idx=np.arange(3);t=.3
  loss,ga,gb,gt=anchor_loss(a,b,idx,t)
  for arr,grad in [(a,ga),(b,gb)]:
   for ix in np.ndindex(arr.shape):
    old=arr[ix];arr[ix]=old+1e-6;lp=anchor_loss(a,b,idx,t)[0];arr[ix]=old-1e-6;lm=anchor_loss(a,b,idx,t)[0];arr[ix]=old
    self.assertAlmostEqual(grad[ix],(lp-lm)/2e-6,places=7)
  self.assertAlmostEqual(gt,(anchor_loss(a,b,idx,t+1e-6)[0]-anchor_loss(a,b,idx,t-1e-6)[0])/2e-6,places=7)
 def test_remote_key_gradients(self):
  rng=np.random.default_rng(5);a=rng.normal(size=(5,3));b=rng.normal(size=(5,3));ref=anchor_loss(a,b,np.arange(5),.2)
  pieces=[anchor_loss(a,b,np.array(ix,dtype=int),.2) for ix in [[0],[1,2,3,4],[]]]
  for k in range(4):np.testing.assert_allclose(sum(p[k] for p in pieces),ref[k],atol=1e-13,rtol=0)
 def test_gradient_ownership_validation(self):
  gs=[np.ones((2,2)),np.ones((2,2))]
  np.testing.assert_equal(owned(collect(gs,2),[1]),[[2,2]])
  with self.assertRaises(ValueError):collect([np.ones((1,2)),np.ones((2,2))],2)
 def test_atomic_optimizer(self):
  s=State.fresh(3,4,5,2);before=s.fingerprint();g={k:np.zeros_like(v) for k,v in s.params.items()};g['left_w1'][0,0]=float('nan')
  with self.assertRaises(ValueError):commit(s,g,0.)
  self.assertEqual(before,s.fingerprint());self.assertEqual(s.step,0)
 def test_reference_multi_step(self):
  data=synthetic(11,3,4);state=State.fresh(3,4,5,2)
  with Trainer(3) as tr:
   for counts in [[2,0,9],[0,10,1],[4,4,3]]:
    expect,expected_report=reference_sharded(state,data,counts)
    got,report=tr.step(state,data,counts)
    self.assertEqual(len(set(report['worker_pids'])),3)
    self.assertNotIn(os.getpid(),report['worker_pids'])
    self.assertAlmostEqual(report['loss'],expected_report['loss'],places=12)
    for k in state.params:np.testing.assert_allclose(got.params[k],expect.params[k],atol=1e-12,rtol=0);np.testing.assert_allclose(got.m[k],expect.m[k],atol=1e-12,rtol=0);np.testing.assert_allclose(got.v[k],expect.v[k],atol=1e-12,rtol=0)
    for k in state.params:np.testing.assert_allclose(report['gradients'][k],expected_report['gradients'][k],atol=1e-12,rtol=0)
    self.assertAlmostEqual(report['scale_gradient'],expected_report['scale_gradient'],places=12)
    self.assertAlmostEqual(got.scale_m,expect.scale_m,places=12);self.assertAlmostEqual(got.scale_v,expect.scale_v,places=12)
    self.assertAlmostEqual(got.log_scale,expect.log_scale,places=12);state=got
 def test_empty_batch_is_no_step(self):
  state=State.fresh(3,4,5,2)
  with Trainer(2) as tr:got,report=tr.step(state,[],[0,0])
  self.assertEqual(state.fingerprint(),got.fingerprint());self.assertEqual(report['loss'],0)
 def test_failed_worker_does_not_publish(self):
  state=State.fresh(3,4,5,2);before=state.fingerprint()
  with Trainer(2) as tr:
   with self.assertRaises(RuntimeError):tr.step(state,synthetic(3,3,4),[1,2],crash_rank=1)
   self.assertEqual(state.fingerprint(),before)
   got,_=tr.step(state,synthetic(3,3,4),[1,2]);self.assertEqual(got.step,1)
 def test_checkpoint_new_topology(self):
  data=synthetic(7,3,4);s=State.fresh(3,4,5,2)
  with Trainer(2) as tr:s,_=tr.step(s,data,[2,5])
  with tempfile.TemporaryDirectory() as d:
   save(d+'/s.json',s);r=load(d+'/s.json');self.assertEqual(r.fingerprint(),s.fingerprint())
   with Trainer(3) as tr:actual,_=tr.step(r,data,[0,6,1])
   expected,_=reference_sharded(s,data,[0,6,1])
   for k in s.params:np.testing.assert_allclose(actual.params[k],expected.params[k],atol=1e-12,rtol=0)
 def test_checkpoint_corruption(self):
  with tempfile.TemporaryDirectory() as d:
   p=d+'/s.json';save(p,State.fresh(3,4,5,2));text=Path(p).read_text();Path(p).write_text(text.replace('adam-v1','broken'))
   with self.assertRaises(ValueError):load(p)

if __name__=='__main__':unittest.main()
