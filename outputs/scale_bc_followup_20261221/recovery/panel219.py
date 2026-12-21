"""Compute the full-photo panel before optional mechanism analyses."""
import sys
from pathlib import Path
lab=Path(__file__).resolve().parents[1]/'available219/replay'
sys.path.insert(0,str(lab))
if __name__=='__main__':
    import stats
    assert all((lab/'data'/f'whole_{tag}.csv').exists() for tag in stats.TAGS)
    stats.total()
    stats.panel()
