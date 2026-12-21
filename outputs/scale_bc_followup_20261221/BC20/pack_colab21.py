"""Build a deterministic code-only bundle for the Drive notebook from this source tree."""
from pathlib import Path
import ast,zipfile,hashlib,sys
FOLDER=Path(__file__).resolve().parent
CODE='bench support green19 photo20 space20 space_summary phase20 grid20 kernel20 route21 route_stats21 overlap21 effect20 contrasts20 tables20 validate20 check_route21 test_route21 test_checkpoint21 drive_checkpoint21 colab_l4'.split()
DOCS='plan pitch_notes space_notes readout_notes content_notes route_notes'.split()
def pack(output):
    entries={}
    for name in [s+'.py' for s in CODE]+[s+'.md' for s in DOCS]:
        data=(FOLDER/name).read_text('utf8').replace('\r\n','\n').encode('utf8')
        if name.endswith('.py'):ast.parse(data)
        entries[name]=data
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED) as z:
        for name,b in sorted(entries.items()):
            entry=zipfile.ZipInfo(name,(2026,12,21,0,0,0))
            # Freeze the host-dependent header to match the original Windows archive on Linux too.
            entry.create_system=0
            entry.external_attr=0o600 << 16
            z.writestr(entry,b)
    with zipfile.ZipFile(output) as z:
        assert set(entries)==set(z.namelist()) and all(z.read(k)==b for k,b in entries.items())
    return hashlib.sha256(output.read_bytes()).hexdigest()
if __name__=='__main__':print(pack(Path(sys.argv[1])))
