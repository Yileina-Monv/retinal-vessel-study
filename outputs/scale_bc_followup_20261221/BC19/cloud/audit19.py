"""Direct alignment and score checks on selected replay controls. Private diagnostics."""
from precision19 import get_cases
from bench import *
from prepare import geometry
import cv2
def main():
    assert cv2.__version__=='5.1.0'
    a,b,jobs=get_cases();dif=[]
    for r in jobs:
        f=Ref(r)
        field,coords,roi,geo=geometry(rgb(r['uid']),50 if r['domain']=='IDRiD' else 45)
        dif.append(float(np.abs(f.grid()-coords).max()))
    print('geometry version challenge',cv2.__version__,len(jobs),'max',max(dif))
    diag=[]
    for p in sorted(RAW.glob('diagnose_*.csv')):
        diag+=csvread(p).to_dict('records')
    dic=dict(n_controls=len(jobs),cv2_alternative=cv2.__version__,max_coordinate_px=max(dif),
             score_repeats=diag,notes='Three discordant I27 photos plus four prespecified position controls. No population inference.')
    (RAW/'numeric.json').write_text(json.dumps(dic,indent=2))
if __name__=='__main__':main()