import time,sys,subprocess
from pathlib import Path
p=Path('/content/continuation/summary/positive.csv')
start=time.monotonic()
while not p.exists():
    if time.monotonic()-start>2400:raise TimeoutError(p)
    time.sleep(5)
for opts in [['--smoke'],[]]:
    subprocess.run([sys.executable,'-B','-u','residual19.py',*opts],cwd='/content',check=True)