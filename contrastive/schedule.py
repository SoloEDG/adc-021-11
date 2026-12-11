def batches(records,size):
    if not isinstance(size,int) or size<=0:raise ValueError('batch size must be positive integer')
    for start in range(0,len(records),size):yield records[start:start+size]

def shard(records,counts):
    if not counts or any(not isinstance(n,int) or n<0 for n in counts) or sum(counts)!=len(records):
        raise ValueError('nonnegative shard counts must cover every occurrence once')
    start=0;out=[]
    for n in counts:
        out.append(records[start:start+n]);start+=n
    return out

def balanced(n,world):
    if world<1:raise ValueError('world must be positive')
    return [n//world+(r<n%world) for r in range(world)]
