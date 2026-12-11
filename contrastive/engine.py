import multiprocessing as mp
import os,time,tracemalloc
import numpy as np
from .pairs import Registry
from .schedule import shard,balanced
from .towers import encode,pullback
from .objective import anchor_loss
from .gradients import collect,owned,parameter_sum
from .state import commit
from .transport import Session,worker_receive

# Each worker owns input vectors and encoder caches for its assigned occurrences.
# Only projected features and their derivatives cross the post-encoding boundary.
def _worker(conn):
    try:
        while True:
            msg=conn.recv()
            if msg is None:return
            step,phase,payload=msg
            if phase!='start':raise RuntimeError('expected start')
            pairs,params,scale,crash=payload
            if crash:os._exit(23)
            tracemalloc.start()
            dl=params['left_w1'].shape[0];dr=params['right_w1'].shape[0]
            left=np.asarray([p.left for p in pairs],dtype=float).reshape(-1,dl)
            right=np.asarray([p.right for p in pairs],dtype=float).reshape(-1,dr)
            a,ca=encode(left,params,'left');b,cb=encode(right,params,'right')
            conn.send((step,'features',(a,b,os.getpid())))
            aa,bb,ix=worker_receive(conn,step,'global')
            result=anchor_loss(aa,bb,ix,scale)
            conn.send((step,'contribution',result))
            ga,gb=worker_receive(conn,step,'owned_gradient')
            pg=pullback(ga,ca,params,'left');pg.update(pullback(gb,cb,params,'right'))
            conn.send((step,'parameter_gradient',pg))
            peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            conn.send((step,'allocation_peak',peak))
            del pairs,params,left,right,a,b,ca,cb,aa,bb,ix,result,ga,gb,pg,payload,msg
    except (EOFError,BrokenPipeError):pass
    finally:conn.close()

class Trainer:
    def __init__(self,world=2,timeout=15.):
        if not isinstance(world,int) or world<1:raise ValueError('positive world required')
        self.world=world;self.timeout=timeout;self._counter=0;self._workers=[];self._connections=[]
    def _start(self):
        context=mp.get_context('spawn')
        for _ in range(self.world):
            parent,child=context.Pipe();p=context.Process(target=_worker,args=(child,),daemon=True)
            p.start();child.close();self._workers.append(p);self._connections.append(parent)
    def close(self):
        # Never send a shutdown frame to a peer that may have stopped reading.
        for p in self._workers:
            if p.is_alive():p.terminate()
        for c in self._connections:c.close()
        for p in self._workers:
            p.join(timeout=2)
            if p.is_alive():p.kill();p.join()
        self._workers=[];self._connections=[]
    def __enter__(self):self._start();return self
    def __exit__(self,*args):self.close()
    def step(self,state,pairs,counts=None,crash_rank=None):
        registry=Registry()
        for p in pairs:registry.add(p)
        if len(registry)!=len(pairs):raise ValueError('deduplicate retransmission before scheduling')
        counts=balanced(len(pairs),self.world) if counts is None else counts
        if len(counts)!=self.world:raise ValueError('one count per worker')
        pieces=shard(pairs,counts)
        if not pairs:return state,{'loss':0.,'worker_pids':[],'skipped':True}
        if not self._workers:self._start()
        self._counter+=1;session=Session(self._connections,self._counter,self.timeout);start=time.perf_counter()
        try:
            for rank,part in enumerate(pieces):session.send(rank,'start',(part,state.params,state.log_scale,rank==crash_rank))
            features=session.receive('features');a=np.concatenate([x[0] for x in features]);b=np.concatenate([x[1] for x in features]);ix=[];offset=0
            for rank,n in enumerate(counts):
                local=np.arange(offset,offset+n);ix.append(local);offset+=n
                session.send(rank,'global',(a,b,local))
            contributions=session.receive('contribution')
            ga=collect([x[1] for x in contributions],len(pairs));gb=collect([x[2] for x in contributions],len(pairs))
            for rank,local in enumerate(ix):session.send(rank,'owned_gradient',(owned(ga,local),owned(gb,local)))
            completed=session.receive('parameter_gradient')
            peaks=session.receive('allocation_peak')
            gradients=parameter_sum(completed,state.params)
            scale_gradient=sum(x[3] for x in contributions)
            updated=commit(state,gradients,scale_gradient)
            return updated,{'loss':sum(x[0] for x in contributions),'gradients':gradients,'scale_gradient':scale_gradient,'worker_pids':[x[2] for x in features],'worker_traced_peak_bytes':peaks,'wire_bytes_sent':session.bytes_sent,'seconds':time.perf_counter()-start,'counts':list(counts)}
        except BaseException:
            self.close()
            raise

def reference(state,pairs):
    if not pairs:return state,{'loss':0.}
    a,ca=encode(np.asarray([p.left for p in pairs]),state.params,'left')
    b,cb=encode(np.asarray([p.right for p in pairs]),state.params,'right')
    loss,ga,gb,gs=anchor_loss(a,b,np.arange(len(pairs)),state.log_scale)
    pg=pullback(ga,ca,state.params,'left');pg.update(pullback(gb,cb,state.params,'right'))
    return commit(state,pg,gs),{'loss':loss,'gradients':pg,'scale_gradient':gs}
