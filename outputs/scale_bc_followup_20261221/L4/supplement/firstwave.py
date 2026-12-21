"""Run the existing PR26 branches in a fresh verified L4 subtree."""
from bootstrap import *
def main():
    limit=time.monotonic()+4000
    while not (out/'READY').exists():
        assert time.monotonic()<limit
        time.sleep(4)
    conf=json.loads((out/'machine.json').read_text())
    assert conf['gpu'] in ('L4','NVIDIA L4')
    for name,cmd in [
        ('green','signal_test.py --paths'),
        ('lattice','lattice.py --extra'),
        ('bands','bands.py')]:
        flag=out/(name+'.ok')
        if flag.exists():continue
        print('START',name,stamp(),flush=True)
        try:
            run(lab/cmd.split()[0],*cmd.split()[1:])
            flag.write_text(stamp())
        except subprocess.CalledProcessError as e:
            print('stage failure',name,e.returncode,flush=True)
    print('END',stamp(),flush=True)
if __name__=='__main__':main()
