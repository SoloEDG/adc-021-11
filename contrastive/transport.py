import time,threading

class Session:
    """Parent-owned step/phase envelope; one deadline includes complete I/O.

    A timed-out session is unusable. The process owner must close/terminate
    its peers so a blocked daemon I/O helper can exit; Trainer does this.
    """
    def __init__(self,connections,step,timeout=15.):
        self.connections=connections;self.step=step;self.deadline=time.monotonic()+timeout;self.bytes_sent=0;self.failed=False
    def _bounded(self,operation):
        remaining=self.deadline-time.monotonic()
        if self.failed or remaining<=0:raise RuntimeError('session deadline expired')
        done=threading.Event();result=[];errors=[]
        def run():
            try:result.append(operation())
            except BaseException as error:errors.append(error)
            finally:done.set()
        threading.Thread(target=run,daemon=True).start()
        if not done.wait(max(0,self.deadline-time.monotonic())):
            self.failed=True
            raise RuntimeError('session I/O deadline expired')
        if errors:
            self.failed=True
            raise RuntimeError('worker I/O failed') from errors[0]
        return result[0]
    def send(self,rank,phase,payload):
        import pickle
        msg=(self.step,phase,payload)
        self.bytes_sent+=len(pickle.dumps(msg,protocol=5))
        self._bounded(lambda:self.connections[rank].send(msg))
    def receive(self,phase):
        out=[]
        for rank,conn in enumerate(self.connections):
            step,kind,payload=self._bounded(conn.recv)
            if step!=self.step or kind!=phase:
                self.failed=True
                raise RuntimeError('phase/step mismatch')
            out.append(payload)
        return out

def worker_receive(conn,step,phase):
    msg=conn.recv()
    if msg is None:raise EOFError('session closed')
    got,kind,value=msg
    if got!=step or kind!=phase:raise RuntimeError('worker phase mismatch')
    return value
