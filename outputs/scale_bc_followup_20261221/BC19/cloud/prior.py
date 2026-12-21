from pathlib import Path
from hashlib import sha256
import zipfile,json
base=Path('/content')
prior={"PR26_L4_green.zip":"ca5333ebad391dfa05cc21670ba8bcafc620cbebd89d4e9e1e0f159384eb84d3","PR26_L4_pitch.zip":"4c95ff87ddf0d60f51d521aff581c070a9e9cfc904b9bd1d5a99c8899c9c7aa2","PR26_L4_sampling.zip":"b276633a29111012ee31f99d8795729a1bbc244b64d4a59da8c13a26edf56537","PR26_L4_summary.zip":"b675e25f1271a3960197f154adb7b088116fa9d9e1d869d4c7188f80104d7241"}
for nm,check in prior.items():
    f=base/nm
    assert sha256(f.read_bytes()).hexdigest()==check
    folder=base/'prior'/nm.split('_')[-1][:-4]
    with zipfile.ZipFile(f) as z:
        names=z.namelist()
        assert all((folder/n).resolve().is_relative_to(folder) for n in names)
        assert len(names)==len(set(names)) and z.testzip() is None
        man=[x for x in names if x.endswith('SHA256SUMS.txt')]
        if man:
            for row in z.read(man[0]).decode('utf-8-sig').splitlines():
                dig,nm2=row.split(None,1)
                assert sha256(z.read(nm2)).hexdigest()==dig
        z.extractall(folder)
        print(folder,len(names),len(man),[x for x in names if x.endswith('.csv')][:14])
print('all prior files valid')