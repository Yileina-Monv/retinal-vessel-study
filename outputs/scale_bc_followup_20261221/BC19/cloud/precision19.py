"""Small repeatability challenge on discordant and fixed reference photos."""
from bench import *
import cv2,subprocess,sys
from paired import evaluate
def get_cases():
    a=getdata('scales','I27')
    b=csvread(OLD/'sampling'/'sampler_I27.csv')
    b=b[b.arm.str.startswith('b0_raw_')].copy();b['arm']=b.arm.str[-1]
    m=a.merge(b,on=['domain','tag','arm','uid'],suffixes=('_new','_old'))
    dif=set(m.loc[((m.D1_new-m.D1_old).abs()>1e-8)|((m.D0_new-m.D0_old).abs()>1e-8),'uid'])
    jobs=[r for r in ROSTER if r['uid'] in dif or r in ROSTER[:2]+ROSTER[-2:]]
    return a,b,jobs
def run(label):
    a,b,jobs=get_cases()
    print(label,'cv2',cv2.__version__,'torch',torch.__version__,torch.backends.cudnn.version(),flush=True)
    records=[]
    with torch.inference_mode('outer' in label):m=model('I27')
    if 'plain' in label:m=m.float()
    if 'channels' in label:m=m.to(memory_format=torch.channels_last)
    if 'fullacc' in label:torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    def variants(m,t,check):
        if 'fp32' in label:
            with torch.autocast('cuda',enabled=False):
                yield from scale_base(m,t,check)
        else:yield from scale_base(m,t,check)
    for r in jobs:
        j,_=evaluate(m,'I27',r,'diag',False,(SIDE,variants))
        records.extend(j)
    d=pd.DataFrame(records)
    outs=[]
    for ref,t in [('prior',b),('fresh',a)]:
        joined=d.merge(t,on=['uid','domain','arm','tag'],suffixes=('','_ref'))
        assert len(joined)==len(d)
        z=dict(experiment=label,cv2=cv2.__version__,reference=ref,N=len(d))
        for col in ['D0','D1','cut','peak_z','tail_z']:
            error=abs(joined[col]-joined[col+'_ref'])
            z[col]=int((error>1.e-8).sum());z[col+'_max']=error.max()
        print(label,ref,'nonmatch D0,D1,cut,peak,tail',[z[k] for k in ['D0','D1','cut','peak_z','tail_z']],'max cutoff',z['cut_max'],flush=True)
        outs.append(z)
    write(pd.DataFrame(outs),RAW/f'diagnose_{label}.csv')
    write(d,RAW/f'replay_{label}.csv')
if __name__=='__main__':
    for label in sys.argv[1:]:run(label)