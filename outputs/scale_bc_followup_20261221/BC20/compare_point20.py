"""Compare the CPU rerun on Windows to the byte-verified Colab point follow-up, allowing only float roundoff."""
from photo20 import *
def check():
    path=BASE/'received'/'BC20_points.zip'
    assert sha(path.read_bytes())=='af5da5e929d3dad98125de668e7e9dfcc6759780d202af6e2b3c5019e895f843'
    with zipfile.ZipFile(path) as z:
        check20(z)
        for item in z.namelist():
            if not item.endswith('.csv'):continue
            a=frame20(io.BytesIO(z.read(item)))
            b=frame20(BASE/item)
            # Canonicalize ordering for stable across-version groupby and sort order.
            keys=[k for k in ['scope','endpoint','domain','tag','uid','weight','metric','cal'] if k in a]
            assert not a.duplicated(keys).any()
            a=a.sort_values(keys).reset_index(drop=True)
            b=b.sort_values(keys).reset_index(drop=True)
            pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1.e-9,atol=1.e-9)
            print('confirmed',item,*a.shape)
    print('PASS Windows and Colab point follow-up')
if __name__=='__main__':check()
