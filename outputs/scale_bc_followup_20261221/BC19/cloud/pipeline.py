"""Sequential, fail-fast Colab jobs, with a time bound while staging inputs."""
import subprocess,time,sys,os,datetime
from pathlib import Path
base=Path('/content')
def main(stages):
    deadline=time.monotonic()+3600
    while not (base/'continuation/READY').exists():
        if time.monotonic()>deadline:raise TimeoutError('inputs')
        time.sleep(5)
    p=base/'continuation/protocol.json'
    assert p.is_file()
    for name in stages:
        args=name.split(',')
        for module in [args[0]]:assert (base/module).is_file()
        print(datetime.datetime.now(datetime.timezone.utc).isoformat(),args,flush=True)
        subprocess.run([sys.executable,'-B','-u',*args],cwd=base,check=True)
    print('completed all',stages,flush=True)
if __name__=='__main__':main(sys.argv[1:])