"""Predeclared protocol: one warmup, five steps, median, retained raw rounds.

Peak traced allocations include NumPy arrays; process RSS is separately sampled
as parent-only high water mark. No worker RSS is claimed. Neither metric claims device/GPU memory.
"""
import sys,os,json,time,tracemalloc,platform,statistics,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from contrastive.pairs import synthetic
from contrastive.state import State
from contrastive.schedule import balanced
from contrastive.engine import Trainer,reference_sharded

def main():
    out=[]
    for n in [256,1024]:
        data=synthetic(n,8,6);s=State.fresh(8,6,64,16);counts=balanced(n,3)
        with Trainer(3) as tr:
            tr.step(s,data,counts)
            for r in range(5):
                tracemalloc.start();t=time.perf_counter();ref,rr=reference_sharded(s,data,counts);rt=time.perf_counter()-t;_,rp=tracemalloc.get_traced_memory();tracemalloc.stop()
                tracemalloc.start();t=time.perf_counter();got,dr=tr.step(s,data,counts);dt=time.perf_counter()-t;_,dp=tracemalloc.get_traced_memory();tracemalloc.stop()
                error=max(float(np.max(np.abs(ref.params[k]-got.params[k]))) for k in s.params)
                assert error<=1e-11
                out.append(dict(n=n,round=r,reference_seconds=rt,distributed_seconds=dt,reference_traced_peak=rp,parent_traced_peak=dp,wire_bytes_sent=dr['wire_bytes_sent'],max_parameter_error=error,worker_pids=dr['worker_pids'],worker_traced_peak_bytes=dr['worker_traced_peak_bytes']))
    print(json.dumps(dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),thread_env={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS']},parent_maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,protocol='warmup1/repeat5/median; process launch excluded; all Python+NumPy traced allocations in parent; RSS high water native units',raw=out,summary=[dict(n=n,reference_seconds_median=statistics.median(x['reference_seconds'] for x in out if x['n']==n),distributed_seconds_median=statistics.median(x['distributed_seconds'] for x in out if x['n']==n)) for n in [256,1024]]),indent=2))
if __name__=='__main__':main()
