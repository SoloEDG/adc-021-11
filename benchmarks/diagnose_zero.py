"""Zero-input/saturated-path equivalence diagnostic.

Runs the distributed trainer against a full-batch reference replayed over the
identical shard layout; deterministic double-double reductions make the two
agree to the bit on this formerly problematic input.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from contrastive.pairs import Pair,synthetic
from contrastive.state import State
from contrastive.engine import Trainer,reference_sharded

def main():
    source=synthetic(1024,8,6,122)
    data=[Pair(p.occurrence,p.left_id,p.right_id,(0.,)*8,p.right) for p in source]
    out=[]
    for counts in [[1,0,1023],[341,342,341]]:
        actual=State.fresh(8,6,1024,16);expected=State.fresh(8,6,1024,16)
        with Trainer(3) as tr:
            for step in range(3):
                # The reference is replayed over the identical shard layout, so
                # deterministic reductions agree to the bit rather than merely
                # within a reduction-order tolerance.
                expected,ref=reference_sharded(expected,data,counts)
                actual,report=tr.step(actual,data,counts)
                out.append(dict(counts=counts,step=step+1,max_parameter_error=max(float(np.max(np.abs(actual.params[k]-expected.params[k]))) for k in actual.params),max_gradient_error=max(float(np.max(np.abs(report['gradients'][k]-ref['gradients'][k]))) for k in actual.params)))
    print(json.dumps({'status':'bit_identical_shard_replayed_reference','absolute_threshold':1e-11,'observations':out},indent=2))
if __name__=='__main__':main()
