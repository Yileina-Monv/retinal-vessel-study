"""Fetch only the additional ordinary U-Net members from the project's public PR22 archives."""
import io, zipfile, hashlib, struct, zlib, time
from pathlib import Path
import urllib.request as http
URL="https://github.com/Yileina-Monv/retinal-vessel-study/releases/download/thin-recall-research-20261122/"
DEST=Path(__file__).resolve().parents[1]/'.work/scale_bc_20261217/source'
# Sizes from the archived PR22 assets.json
FILES=[(1,2028,373681174),(2,2029,373682785)]
def part(url,a,b,size):
    assert url.startswith(URL) and 0<=a<=b<size
    for j in range(4):
        try:
            req=http.Request(url,headers={'Range':f'bytes={a}-{b}','User-Agent':'retinal-vessel-research-replay/1'})
            with http.urlopen(req,timeout=100) as r:
                assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{size}',(r.status,r.headers['Content-Range'])
                data=r.read(b-a+1)
                assert len(data)==b-a+1
                return data
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:100],flush=True)
            if j==3:raise
            time.sleep(1+j)
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for fold,seed,size in FILES:
        url=URL+f'control-fold{fold}-{seed}.zip'
        member=f'outputs/refined_idrid_20261121/fold_{fold}/rgb_only/base_{seed}/weights.pt'
        path=DEST/f'I{seed%100}_fold{fold}.pt'
        tail=part(url,size-65536,size-1,size)
        with zipfile.ZipFile(io.BytesIO(tail)) as z:
            m=z.getinfo(member)
            offset=size-len(tail)+m.header_offset
            assert m.file_size==31074403 and 0<m.compress_size<32000000
        if not path.exists():
            buf=part(url,offset,min(size-1,offset+m.compress_size+1023),size)
            assert buf[:4]==b'PK\x03\x04'
            name_len,extra=struct.unpack_from('<HH',buf,26)
            assert buf[30:30+name_len].decode()==member
            start=30+name_len+extra
            assert m.compress_type in (zipfile.ZIP_DEFLATED,zipfile.ZIP_STORED)
            src=buf[start:start+m.compress_size]
            data=zlib.decompress(src,-15) if m.compress_type==zipfile.ZIP_DEFLATED else src
            assert len(data)==m.file_size and zlib.crc32(data)==m.CRC
            with path.open('xb') as s:s.write(data)
        raw=path.read_bytes()
        assert len(raw)==m.file_size and zlib.crc32(raw)==m.CRC
        print(path.name,m.file_size,hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=='__main__':main()
