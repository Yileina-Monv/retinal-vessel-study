"""Run these studies inside a Colab L4 AFTER placing PR26-219-private.zip in /content.

Everything else is created in /content on that single L4. No external requests.
A prior result bundle is unnecessary. Assumes the provided source files are in
/content, not in the system Python installation. See the study guide.
"""
import os,sys,subprocess,hashlib
from pathlib import Path
assert Path(__file__).resolve().parent==Path('/content')
import torch
assert torch.cuda.is_available() and torch.cuda.get_device_name(0) in ('NVIDIA L4','L4')
import bootstrap as b
STEP=[
 ('green-paths','signal_test.py','--paths'),('green-check','green_check.py'),
 ('local-pitch','lattice.py','--extra'),('local-check','original_stats.py','lattice'),
 ('bands','bands.py'),('bands-check','original_stats.py','bands'),
 ('gradient','derivative.py'),('recombine','recombine.py'),('pitch','pitch.py'),
 ('crossweights','crossweights.py'),('operations','operands.py'),('operations-check','operations_stats.py'),
 ('sampling','sampling.py')]
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--through',choices=[k[0] for k in STEP]+['prepare'],default='prepare')
    args=p.parse_args()
    source=b.base/'PR26-219-private.zip'
    assert source.is_file(),source
    if not (b.out/'READY').is_file():b.setup()
    assert b.digest(source)=='c24d0601573d9780ce4e3e010a68f8b4366743614d11aae7451013d7b42a998e'
    if args.through=='prepare':raise SystemExit(0)
    journal=b.out/'repeat'
    journal.mkdir(exist_ok=True)
    for key,f,*opts in STEP:
        flag=journal/(key+'.ok')
        file=b.lab/f if f in ['bands.py','signal_test.py','lattice.py'] else b.base/f
        if not flag.exists():
            b.run(file,*opts)
            flag.write_text(b.stamp())
        print(key,flag.read_text(),flush=True)
        if key==args.through:break
