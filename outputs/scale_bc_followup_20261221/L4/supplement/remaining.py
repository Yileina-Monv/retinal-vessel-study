"""Run the incomplete stages on the replacement L4, in one bounded job."""
from stages import *
if __name__=='__main__':
    lock=(out/'remaining.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (out/'restoration.json').is_file()
    print('START replacement',stamp(),flush=True)
    for key,script in [('pitch','pitch'),('pitch_link','pitch_link'),('crossweights','crossweights'),
                        ('operands','operands'),('operations_stats','operations_stats'),('sampling','sampling'),
                        ('band_bridge','band_bridge'),('verify_all','verify_all'),('atlas','atlas')]:
        job(key,script)
    print('END replacement',stamp(),flush=True)
