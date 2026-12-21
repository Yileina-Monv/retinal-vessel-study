"""Inspect only project-related filename markers in the old notebook folder. No notebook code is executed."""
import sys,json,getpass,urllib.request,urllib.parse,re,hashlib
def check_one(number):
    data=getpass.getpass('Notebook '+str(number)+'> ')
    if data=='end':return False
    if data=='skip':return True
    try:
        link,length,digest=data.rsplit(' ',2)
        url=urllib.parse.urlparse(link)
        assert url.scheme=='https' and url.hostname.endswith('.oaiusercontent.com') and not url.username
        assert int(length)<12000
        with urllib.request.urlopen(link,timeout=22) as stream:doc=stream.read(int(length)+1)
        assert len(doc)==int(length) and hashlib.sha256(doc).hexdigest()==digest
        obj=json.loads(doc)
        text=json.dumps(obj.get('cells',[]),ensure_ascii=False)
        matched=[s for s in ('maples','messidor','adcis','Base11','Base34','maples_dr','additionaldata','fives','IDRiD','retinal','dataset_record','drive.mount','MyDrive','files.download','.tif') if s.lower() in text.lower()]
        print('Verified',number,len(doc),'markers',matched,flush=True)
    except Exception as e: print('CHECK_FAILED',number,type(e).__name__,flush=True)
    return True
for idx in range(7):
    if not check_one(idx):break
