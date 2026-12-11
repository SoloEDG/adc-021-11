import subprocess,sys,unittest

class Deadlines(unittest.TestCase):
    def run_probe(self,operation):
        script='''import multiprocessing as mp, os, time
from contrastive.transport import Session
parent,child=mp.Pipe()
s=Session([parent],1,timeout=.05)
start=time.monotonic()
try:
 OPERATION
except RuntimeError:
 assert time.monotonic()-start<.5
else:
 raise AssertionError('deadline not enforced')
finally:
 child.close();parent.close()
'''.replace(' OPERATION',' '+operation)
        result=subprocess.run([sys.executable,'-c',script],capture_output=True,text=True,timeout=1)
        self.assertEqual(result.returncode,0,result.stderr)
    def test_nonreading_peer_send_has_deadline(self):
        self.run_probe("s.send(0,'large',b'x'*8_000_000)")
    def test_partial_receive_has_deadline(self):
        self.run_probe("os.write(child.fileno(),b'\\x00\\x10\\x00\\x00x');s.receive('x')")

if __name__=='__main__':unittest.main()
