"""Calculate the planned summaries as soon as all five weights in each block are complete."""
import datetime,subprocess,sys,time
from pathlib import Path
B=Path('/content')
P=B/'continuation/evidence'
def wait(tag,name='research'):
    start=time.monotonic()
    while not (P/tag).is_file():
        if time.monotonic()-start>6*3600:raise TimeoutError(tag)
        if 'Traceback' in (B/f'{name}.log').read_text():raise RuntimeError(name+' failed first')
        time.sleep(5)
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(),tag,flush=True)
if __name__=='__main__':
    for source,mode in [('scales_quality_M28.csv','scales'),('green19_quality_M27.csv','green'),('h2_quality_M27.csv','grid')]:
        wait(source)
        subprocess.run([sys.executable,'-B','-u','summary19.py',mode],cwd=B,check=True)
    print('summaries ready',flush=True)