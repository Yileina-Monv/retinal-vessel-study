"""Bounded, sequential Colab job. Each stage persists evidence and status before the next."""
from bootstrap import *
import fcntl,traceback
def job(label,name,args=()):
    flag=out/(label+'.ok')
    if flag.exists():
        print('already completed',label,flush=True);return
    print('START',label,stamp(),flush=True)
    try:
        run(base/(name+'.py'),*args)
        flag.write_text(stamp())
        print('DONE',label,stamp(),flush=True)
    except Exception:
        print('ERROR',label,stamp(),flush=True);traceback.print_exc()
def wait(name):
    start=time.monotonic()
    while not (out/(name+'.ok')).exists():
        t=(base/'firstwave.log').read_text(errors='replace')
        if 'stage failure '+name in t or '\nEND ' in t:return False
        if time.monotonic()-start>4*3600:raise TimeoutError(name)
        time.sleep(8)
    return True
if __name__=='__main__':
    lock=(out/'stages.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if wait('green'):job('green_check','green_check')
    if wait('lattice'):job('lattice_check','original_stats',['lattice'])
    if wait('bands'):job('bands_check','original_stats',['bands'])
    job('gradient','derivative')
    job('recombine','recombine')
    job('pitch','pitch')
    print('END',stamp(),flush=True)
