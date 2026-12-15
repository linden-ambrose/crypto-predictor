"""Independent, stdlib-only acquisition worker and atomic spool consumer.

The worker never imports torch, takes a runner lock, or refreshes old measurements.
Linux parent-death signals bound orphan lifetime even when Caps uses os._exit.
"""
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

COMMAND=('nvidia-smi','--query-gpu=memory.used,memory.total,memory.free','--format=csv,noheader,nounits')
MIB=1024**2


def parent_death(parent_pid):
    """Called before query exec as well as at worker startup (single threaded)."""
    if sys.platform!='linux':raise RuntimeError('Linux parent-death support required')
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL)!=0:raise OSError(ctypes.get_errno(),'PR_SET_PDEATHSIG')
    if os.getppid()!=parent_pid:os._exit(126)


def atomic(path,record):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,allow_nan=False))
    os.replace(temporary,path)


def worker(directory,parent_pid,command=COMMAND,interval=.1,timeout=2.):
    parent_death(parent_pid)
    worker_pid=os.getpid()
    root=Path(directory);sequence=0
    while True:
        sequence+=1;requested=time.monotonic()
        atomic(root/'status.json',dict(sequence=sequence,status='querying',requested_monotonic=requested,
            heartbeat_monotonic=requested,worker_pid=os.getpid()))
        try:
            result=subprocess.run(command,capture_output=True,text=True,timeout=timeout,
                preexec_fn=lambda:parent_death(worker_pid))
            completed=time.monotonic();duration=completed-requested
            if result.returncode:raise RuntimeError('query exit '+str(result.returncode))
            if not 0<=duration<=timeout:raise RuntimeError('query acquisition exceeded bounded2s contract')
            lines=result.stdout.strip().splitlines()
            if len(lines)!=1:raise ValueError('single-device telemetry required')
            used,total,free=[int(value.strip())*MIB for value in lines[0].split(',')]
            if total<=0 or not 0<=used<=total or not 0<=free<=total:raise ValueError('invalid GPU memory values')
            record=dict(sequence=sequence,status='received',requested_monotonic=requested,
                received_monotonic=completed,monotonic=completed,query_seconds=duration,
                acquisition_uncertainty_seconds=duration,used_bytes=used,total_bytes=total,free_bytes=free)
        except Exception as error:
            completed=time.monotonic()
            record=dict(sequence=sequence,status='error',requested_monotonic=requested,
                received_monotonic=completed,query_seconds=completed-requested,
                error_type=type(error).__name__,error=str(error))
        record['publication_started_monotonic']=time.monotonic()
        atomic(root/('%012d.json'%sequence),record)
        publication_completed=time.monotonic()
        atomic(root/'status.json',dict(record,worker_pid=os.getpid(),
            record_publication_completed_monotonic=publication_completed,heartbeat_monotonic=publication_completed))
        if record['status']=='error':return
        time.sleep(interval)


class ProcessTelemetry:
    COMMAND=COMMAND
    def __init__(self,command=None):
        self.clock=time.monotonic;self.command=tuple(command or COMMAND)
        self._samples=[];self._errors=[];self._lock=threading.RLock()
        self.process=None;self.directory=None;self.closed=False;self.sequence=0
        self.inflight=None;self.last_query=None;self.status=None
        self.stats=dict(query_count=0,sample_count=0,peak_used_bytes=None,peak_conservative_bytes=None,max_query_seconds=0.)
    def _error(self,message):
        if message not in self._errors:self._errors.append(message)
    def _drain(self):
        with self._lock:
            if self.directory is None:return
            try:
                for path in sorted(self.directory.glob('[0-9]*.json')):
                    record=json.loads(path.read_text());self._accept(record);path.unlink()
                status=self.directory/'status.json'
                if status.exists():
                    value=json.loads(status.read_text());now=self.clock()
                    heartbeat=value['heartbeat_monotonic']
                    if not isinstance(heartbeat,(int,float)) or not math.isfinite(heartbeat) or heartbeat>now:
                        raise ValueError('invalid worker heartbeat clock')
                    self.status=value
                    self.inflight=value if value['status']=='querying' else None
                if self.process is not None and self.process.poll() is not None and not self.closed:
                    self._error('telemetry worker exited '+str(self.process.returncode))
            except Exception as error:self._error('invalid telemetry publication: '+str(error))
    def _accept(self,record):
        now=self.clock();seq=record.get('sequence')
        if type(seq) is not int or seq!=self.sequence+1:raise ValueError('nonconsecutive query sequence')
        requested=record['requested_monotonic'];completed=record['received_monotonic'];published=record['publication_started_monotonic']
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in (requested,completed,published)) or not 0<=requested<=completed<=published<=now:
            raise ValueError('invalid acquisition/publication clock')
        if self.last_query is not None and requested<self.last_query['received_monotonic']:raise ValueError('query clock regressed')
        duration=record['query_seconds']
        if not isinstance(duration,(int,float)) or not math.isfinite(duration) or abs(duration-(completed-requested))>1e-6:
            raise ValueError('invalid query duration')
        if record['status']=='received':
            if not 0<=duration<=2.:raise ValueError('query exceeded duration bound')
            used,total,free=(record[k] for k in ('used_bytes','total_bytes','free_bytes'))
            if any(type(v) is not int for v in (used,total,free)) or total<=0 or not 0<=used<=total or not 0<=free<=total:raise ValueError('invalid memory values')
            record=dict(record,consumer_observed_monotonic=now)
            self._samples.append(dict(record));self.stats['sample_count']+=1
            self.stats['peak_used_bytes']=max(self.stats['peak_used_bytes'] or 0,used)
            self.stats['peak_conservative_bytes']=max(self.stats['peak_conservative_bytes'] or 0,total-free)
        elif record['status']=='error':self._error(record['error_type']+': '+record['error'])
        else:raise ValueError('invalid query status')
        self.sequence=seq;self.last_query=dict(record);self.stats['query_count']+=1
        self.stats['max_query_seconds']=max(self.stats['max_query_seconds'],duration)
    @property
    def samples(self):self._drain();return self._samples
    @samples.setter
    def samples(self,value):self._samples=value
    @property
    def errors(self):self._drain();return self._errors
    def __enter__(self):
        if self.process is not None:raise RuntimeError('sampler already started')
        self.directory=Path(tempfile.mkdtemp(prefix='highres-telemetry-'))
        self.process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),str(self.directory),str(os.getpid()),json.dumps(self.command)],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        return self
    def __exit__(self,*args):
        self.closed=True
        if self.process is not None:
            self.process.terminate()
            try:self.process.wait(timeout=3.)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=1.)
        self._drain()
        if self.directory is not None:shutil.rmtree(self.directory);self.directory=None
    def diagnostics(self):
        from crypto_predictor.highres_memory import telemetry_contract
        self._drain();now=self.clock();last=self._samples[-1] if self._samples else None
        return dict(contract=telemetry_contract(),stats=dict(self.stats),last_samples=[dict(s) for s in self._samples[-16:]],
            observed_monotonic=now,receipt_age_seconds=now-last['received_monotonic'] if last else None,
            publication_upper_bound_seconds=last['consumer_observed_monotonic']-last['publication_started_monotonic'] if last and 'consumer_observed_monotonic' in last else None,
            query_inflight_age_seconds=now-self.inflight['requested_monotonic'] if self.inflight else None,
            query_inflight=self.inflight,last_query=self.last_query,worker_status=self.status,
            worker_pid=self.process.pid if self.process else None,worker_exit_code=self.process.poll() if self.process else None,
            errors=list(self._errors[-16:]))


if __name__=='__main__':worker(sys.argv[1],int(sys.argv[2]),tuple(json.loads(sys.argv[3])))
