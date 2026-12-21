"""Run explicit BC20 steps in order, log command lines and return values. No scheduled actions."""
import os,sys,datetime,subprocess,re
from pathlib import Path
base=Path(__file__).resolve().parent
logs=base/'received'
logs.mkdir(exist_ok=True)
def ts():return datetime.datetime.now(datetime.timezone.utc).isoformat()
if __name__=='__main__':
    name=sys.argv[1]
    assert re.fullmatch(r'[a-zA-Z0-9_]+',name)
    steps=' '.join(sys.argv[2:]).split(' + ')
    with (logs/(name+'.log')).open('x',encoding='utf-8') as log:
        def pr(line):
            log.write(line.rstrip()+'\n');log.flush()
            print(line.rstrip(),flush=True)
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
        for step in steps:
            args=step.split()
            assert re.fullmatch(r'[a-zA-Z0-9_]+\.py',args[0]) and (base/args[0]).exists()
            pr(ts()+' run '+step)
            p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,encoding='utf-8',errors='replace',cwd=base,env=env,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            for line in p.stdout:pr(line)
            ret=p.wait()
            pr(ts()+f' exit={ret} '+step)
            if ret:sys.exit(ret)
        pr(ts()+' DONE '+name)
