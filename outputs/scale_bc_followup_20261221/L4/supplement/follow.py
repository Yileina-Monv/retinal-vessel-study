"""Single-session follow-up. Wait for the submitted GPU stages to avoid overlap."""
from stages import *
if __name__=='__main__':
    lock=(out/'follow.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    while '\nEND ' not in (base/'extra.log').read_text(errors='replace'):
        if time.monotonic()-start>11*3600:raise TimeoutError('extended stages')
        time.sleep(12)
    job('pitch_link','pitch_link')
    job('band_bridge','band_bridge')
    job('verify_all','verify_all')
    job('atlas','atlas')
    print('END',stamp(),flush=True)
