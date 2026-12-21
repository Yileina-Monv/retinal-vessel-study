from pathlib import Path
import time,subprocess,sys
p=Path('/content/continuation/summary/green19.csv')
start=time.monotonic()
while not p.is_file():
    if time.monotonic()-start>1800:raise TimeoutError(p)
    time.sleep(5)
subprocess.run([sys.executable,'-B','-u','positive19.py'],cwd='/content',check=True)