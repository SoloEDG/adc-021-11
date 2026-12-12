import argparse,json
import numpy as np
from .pairs import synthetic,read_jsonl
from .state import State
from .schedule import batches,balanced
from .engine import Trainer,reference_sharded
from .checkpoint import save,load

def main():
    p=argparse.ArgumentParser(description='Real CPU multiprocess contrastive training')
    p.add_argument('--input');p.add_argument('--pairs',type=int,default=17);p.add_argument('--batch',type=int,default=11)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--steps',type=int,default=2)
    p.add_argument('--hidden',type=int,default=32);p.add_argument('--embedding',type=int,default=16)
    p.add_argument('--checkpoint');p.add_argument('--restore');args=p.parse_args()
    data=read_jsonl(args.input) if args.input else synthetic(args.pairs)
    if not data:raise ValueError('demo requires at least one pair')
    state=load(args.restore) if args.restore else State.fresh(len(data[0].left),len(data[0].right),args.hidden,args.embedding)
    reports=[]
    with Trainer(args.workers) as trainer:
        for epoch in range(args.steps):
            for batch in batches(data,args.batch):
                counts=balanced(len(batch),args.workers)
                expected,ref=reference_sharded(state,batch,counts)
                state,report=trainer.step(state,batch,counts)
                error=max(float(np.max(np.abs(state.params[k]-expected.params[k]))) for k in state.params)
                if error>1e-11:raise AssertionError('distributed update mismatch')
                reports.append({k:v for k,v in report.items() if k!='gradients'})
                reports[-1].update(step=state.step,parameter_max_abs_error=error)
    if args.checkpoint:save(args.checkpoint,state)
    print(json.dumps({'reports':reports,'state_sha256':state.fingerprint()},indent=2))
if __name__=='__main__':main()
