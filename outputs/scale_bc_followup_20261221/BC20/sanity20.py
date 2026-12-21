"""Independent algebraic checks and short unit tests outside model execution."""
import ast
from pathlib import Path
base=Path(__file__).resolve().parent
for f in base.glob('*.py'):
    ast.parse(f.read_text(encoding='utf8'))
import kernel20
print('bilinear direct-vs-mapped',kernel20.stencil_check())
from photo20 import *
print('checked all BC20 sources')
from space_summary import lineprofile,vectors
t=np.arange(-4,4.125,.25)
a=np.maximum(1-np.abs(t-.5)/2,0)
r=lineprofile(a[None],t,.3)
assert abs(r['disp'][0]-.5)<1.e-10 and r['width'][0]==2.
assert vectors(np.array([[0,0],[0,1],[0,2]]))[0].shape==(2,2)
assert vectors(np.array([[0,0],[0,1],[0,2]]))[1].shape==(3,1)
assert vectors(np.array([[0,0],[0,1],[1,1]]))[1].shape==(3,0)
print('response geometry tests PASS')
z=np.array([1,0,1,0],bool);h=np.array([0,0,1,1],bool)
test=paired20(z,h,z,h)
assert test['rel_l']==test['back_l']==test['both_l']==1. and test['net']==0.
a,b=match20(np.array([1,1,0,0],bool),np.array([0,0,1,1],bool),np.array([0.,.1,.2,-.1]),.13)
assert len(a)==len(b)==2 and b.tolist()==[3,2]
print('paired identification and maximum-cardinality tests PASS')
