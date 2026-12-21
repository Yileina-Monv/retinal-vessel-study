"""Run the same diagnostic in a private, temporary copy of OpenCV 5.1, without modifying the system installation."""
import os,subprocess,sys
from pathlib import Path
target=Path('/content/onlycv51')
if not (target/'cv2').exists():
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--target',str(target),
                    '--no-deps','--only-binary=:all:','opencv-python-headless==5.1.0.95'],check=True)
env=os.environ.copy()
env['PYTHONPATH']=str(target)+os.pathsep+env.get('PYTHONPATH','')
subprocess.run([sys.executable,'-B','-c',"import cv2;assert cv2.__version__=='5.1.0';print(cv2.__file__)"],env=env,check=True)
subprocess.run([sys.executable,'-B','-u','precision19.py','cv51'],env=env,check=True)