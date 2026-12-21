"""Continue the PR's B/C questions after the first group finishes, in the same session."""
from stages import *
if __name__=='__main__':
    lock=(out/'extra.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    while '\nEND ' not in (base/'stages.log').read_text(errors='replace'):
        if time.monotonic()-start>10*3600:raise TimeoutError('main stages')
        time.sleep(12)
    job('crossweights','crossweights')
    job('operands','operands')
    job('operations_stats','operations_stats')
    job('sampling','sampling')
    print('END',stamp(),flush=True)
