"""Run on a temporary Colab CPU kernel. Synthetic TIFFs never leave the scratch directory."""
from PIL import Image
from types import SimpleNamespace
from pathlib import Path
import sys, io, zipfile, tempfile, importlib
from collections import Counter
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import messidor_check
m = importlib.reload(messidor_check)
def verify_receiver():
    with tempfile.TemporaryDirectory(dir='/content') as tmp:
        args=SimpleNamespace(folder=Path(tmp),labels=Path('/content/MAPLES-DR.zip'),
                             needed=Path('/content/MAPLES_needed.csv'),prior=None,pixels=False)
        zero=m.scan(args)
        keys=zero['missing_target_ids']
        assert len(keys)==60 and zero['summary']['target_matches']==0
        print('PASS no photographs:',zero['summary'])
        sizes={}
        with zipfile.ZipFile(args.labels) as z:
            for key in keys:
                for tag in m.MASKS:
                    with Image.open(io.BytesIO(z.read(f'test/{tag}/{key}.png'))) as im:
                        im.load()
                        if tag=='Vessels':
                            assert im.getbbox() is not None
                            sizes[key]=im.size
                        assert sizes[key]==im.size
        print('PASS all 240 public target masks in matching dimensions:',dict(Counter(sizes.values())))
        def tiff(size,col):
            b=io.BytesIO()
            with Image.new('RGB',size,(col,2,3)) as im:
                im.save(b,format='TIFF',compression='tiff_lzw')
            return b.getvalue()
        tests=0
        def expect(problem):
            try:
                m.scan(args)
            except ValueError as ex:
                if problem not in str(ex):raise
                print('PASS rejected',problem)
                return
            raise AssertionError('unexpected acceptance: '+problem)
        f=args.folder/'Base11.zip'
        key=keys[0]
        member='subdir/'+key+'.tif'
        with zipfile.ZipFile(f,'w') as z:
            z.writestr(member,tiff(sizes[key],5))
        args.pixels=True
        assert m.scan(args)['summary']['target_matches']==1
        print('PASS single matching test ID with synthetic RGB')
        with zipfile.ZipFile(f,'a') as z:
            z.writestr('duplicate/'+key+'.TIFF',tiff(sizes[key],6))
        expect('Repeated photo ID')
        with zipfile.ZipFile(f,'w') as z:
            z.writestr(member,tiff((2240,1488) if sizes[key]==(1440,960) else (1440,960),5))
        expect('Mask size mismatch')
        with zipfile.ZipFile(f,'w') as z:
            for i,k in enumerate(keys):
                z.writestr('subdir/'+k+'.tif',tiff(sizes[k],i+1))
        assert m.scan(args)['summary']['target_matches']==60
        print('PASS check of 60 synthetic TIFFs. REAL MESSIDOR photos in this test: 0.')
verify_receiver()
