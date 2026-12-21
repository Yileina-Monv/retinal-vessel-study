"""Immutable photo-level commits for one frozen Colab environment. No background agents or keep-alive requests."""
from pathlib import Path
import io,os,hashlib,time,json,zipfile,uuid,re,datetime,errno
STAGES=('space20','early_ref21','grid20','route21')
TAGS=('I27','M27','I28','I29','M28')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(b):return hashlib.sha256(b).hexdigest()
def encode(data):return json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2).encode('utf8')
def write(path,data):
    """A failed transfer leaves the preceding commit usable."""
    path=Path(path)
    for i in range(4):
        tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.partial')
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            with tmp.open('xb') as f:
                f.write(data);f.flush()
                try:os.fsync(f.fileno())
                except OSError as e:
                    if e.errno not in [errno.EINVAL,errno.ENOTSUP]:raise
            if digest(tmp.read_bytes())!=digest(data):raise OSError('short upload')
            os.replace(tmp,path)
            if digest(path.read_bytes())!=digest(data):raise OSError('readback failed')
            return
        except OSError:
            if i==3:raise
            time.sleep(2**i)
def checked(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names=z.namelist()
        assert len(set(names))==len(names)
        h=json.loads(z.read('SHA256.json'))
        assert set(h)|{'SHA256.json'}==set(names) and 'SHA256.json' not in h
        for name,code in h.items():
            assert '\\' not in name and '..' not in Path(name).parts and not Path(name).is_absolute()
            if digest(z.read(name))!=code:raise ValueError('bad member')
        return {n:z.read(n) for n in h}
def bundle(records):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n,v in records.items():z.writestr(n,v,compress_type=zipfile.ZIP_STORED if n.endswith(('.zip','.npz')) else zipfile.ZIP_DEFLATED)
        z.writestr('SHA256.json',encode({k:digest(v) for k,v in records.items()}))
    return b.getvalue()
def validate(stage,tag,uid,j,b):
    import numpy as np
    assert stage in STAGES and tag in TAGS and re.fullmatch('[0-9a-f]{12}',uid)
    a=json.loads(j);rows=a['rows'];meta=a['audit']
    assert meta['uid']==uid and meta['tag']==tag
    assert len(rows)=={'space20':30 if meta['sites'] else 2,'early_ref21':6,'grid20':24,'route21':46}[stage]
    with np.load(io.BytesIO(b),allow_pickle=False) as f:
        keys=f['arms'].tolist();scores=f['targets'];pick=f['pick']
        d={r['arm']:r for r in rows}
        assert len(set(keys))==len(keys)==len(rows) and set(d)==set(keys)
        assert all(row['uid']==uid and row['tag']==tag and row['used_fp']*1000<=15*row['ring'] for row in rows)
        assert len(pick)==meta['sites'] and scores.shape[0]==len(rows) and scores.shape[-1]==rows[0]['n']
        assert np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1))
        hits=scores[:,:2].astype('float64')>np.array([d[k]['cut'] for k in keys])[:,None,None]
        for j in [0,1]:
            np.testing.assert_allclose(hits[:,j].mean(1),[d[k]['D'+str(j)] for k in keys],rtol=0,atol=1.e-10)
            if len(pick):np.testing.assert_allclose(hits[:,j][:,pick].mean(1),[d[k]['site_D'+str(j)] for k in keys],rtol=0,atol=1.e-10)
    return True
class Store:
    def __init__(self,root,identity,guard=lambda:None):
        self.guard=guard;self.guard()
        self.identity=identity
        self.key=digest(encode(identity))[:20]
        self.run=uuid.uuid4().hex
        self.root=Path(root)/self.key
        self.marker=self.root/'active.json'
        old=self.root/'environment.json'
        if old.exists() and json.loads(old.read_text('utf8'))!=identity:raise RuntimeError('incompatible environment')
        write(old,encode(identity))
        write(self.marker,encode(dict(run=self.run,started=now())))
    def own(self):
        self.guard()
        if json.loads(self.marker.read_text('utf8'))['run']!=self.run:raise RuntimeError('Newer run opened on another client. Stopping here.')
    def status(self,state,**info):
        self.own()
        data=encode(dict(state=state,utc=now(),environment=self.key,**info))
        write(self.root/'progress.json',data)
        write(self.root.parent/'latest.json',data)
    def folder(self,stage,tag):
        assert stage in STAGES and tag in TAGS
        return self.root/'checkpoints'/stage/tag
    def store(self,stage,tag,uid,j,b):
        self.own()
        validate(stage,tag,uid,j,b)
        manifest=dict(environment=self.key,stage=stage,tag=tag,uid=uid)
        blob=bundle({'meta.json':encode(manifest),'row.json':j,'scores.npz':b})
        path=self.folder(stage,tag)/(uid+'-'+digest(blob)+'.zip')
        write(path,blob)
        return path
    def restore(self,stage,tag,folder,roster):
        self.own()
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        good={};corrupt=0
        for p in sorted(self.folder(stage,tag).glob('*.zip')):
            m=re.fullmatch('([a-f0-9]{12})-([a-f0-9]{64})[.]zip',p.name)
            if not m or m[1] not in roster:continue
            uid=m[1]
            blob=p.read_bytes()
            if digest(blob)!=m[2]:
                corrupt+=1
                continue
            x=checked(blob)
            if json.loads(x['meta.json'])!=dict(environment=self.key,stage=stage,tag=tag,uid=uid):raise ValueError('mismatched case or environment')
            j,b=x['row.json'],x['scores.npz']
            validate(stage,tag,uid,j,b)
            if uid in good and good[uid]!=(digest(j),digest(b)):raise RuntimeError('conflicting complete commits under this identity')
            good[uid]=(digest(j),digest(b))
            (folder/(uid+'.npz')).write_bytes(b)
            (folder/(uid+'.json')).write_bytes(j)
        if corrupt:print('Ignored incomplete or corrupt transfers',corrupt,flush=True)
        return set(good)
    def save_result(self,name,records):
        self.own()
        b=bundle(records)
        h=digest(b)
        path=self.root/'results'/(name+'-'+h[:16]+'.zip')
        write(path,b)
        checked(path.read_bytes())
        return path.name
