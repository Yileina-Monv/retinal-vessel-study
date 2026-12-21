"""Validate the freshly extracted, first-party offline notebook in a separate kernel."""
from pathlib import Path
import asyncio,os,sys,json
import nbformat
from nbclient import NotebookClient
HOME=Path(__file__).resolve().parents[1]
test=Path.cwd().resolve()
assert test.parent.parent==HOME and test.parent.name.startswith('kit_test_') and test.name=='PR26'
fresh=nbformat.read(test/'实验入口.ipynb',as_version=4)
original=nbformat.read(HOME/'实验入口.ipynb',as_version=4)
assert [(c.cell_type,c.source) for c in fresh.cells]==[(c.cell_type,c.source) for c in original.cells]
assert not any(c.get('outputs') for c in fresh.cells)
assert not (test/'available219/replay/results/panel.csv').is_file()
assert (test/'recorded219/results/panel.csv').is_file()
nbformat.validate(fresh)
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
client=NotebookClient(fresh,timeout=360,kernel_name='python3',resources={'metadata':{'path':str(test)}})
asyncio.run(client.async_execute())
nbformat.validate(fresh)
outputs=[q for c in fresh.cells if c.cell_type=='code' for q in c.outputs]
assert 'recorded219/results/panel.csv' in ''.join(q.get('text','') for q in outputs)
assert sum('image/png' in q.get('data',{}) for q in outputs)==1
assert len([c for c in fresh.cells if c.cell_type=='code' and c.execution_count])==8
runs=list((test/'experiments').glob('lab_*'))
assert len(runs)==1
prior=sorted((HOME/'experiments').glob('lab_*'))[-1]
for k in ['per_image.csv','summary.csv']:assert (prior/k).read_bytes()==(runs[0]/k).read_bytes()
print('Standalone notebook PASS, 8 code cells, recorded baseline, GPU trial and saved local demonstration match.',flush=True)
