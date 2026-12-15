import numpy as np
import pytest
from industrial_qa.real_only_training import expanded_rows, real_schedule, row_at

class Dummy:
    def __init__(self):
        self.groups=[(("R01","train",str(i)),None) for i in range(27)]
        self.groups += [(("S01","train","0"),None)]
        self.ends=list(range(25,25*(len(self.groups)+1),25))
    def locate(self,index):
        key,_=self.groups[index//25]
        start=index%25
        return key,start,tuple(range(start,start+8)),()

def test_expansion_preserves_original_and_disjoint_windows():
    ds=Dummy()
    old=[row_at(ds,i*25+8) for i in range(16)]
    a=expanded_rows(ds,old)
    assert a==expanded_rows(ds,old)
    assert a[:16]==old and len(a)==32
    assert len({r["sequence"] for r in a})==27
    assert all(r["device"]=="R01" for r in a)
    seen={}
    for r in a:
        p=set(r["positions"])
        assert not (seen.get(r["sequence"],set()) & p)
        seen.setdefault(r["sequence"],set()).update(p)

@pytest.mark.parametrize("n,steps",[(16,8),(16,16),(32,16)])
def test_schedule_exact_draws(n,steps):
    ds=Dummy()
    old=[row_at(ds,i*25+8) for i in range(16)]
    rows=old if n==16 else expanded_rows(ds,old)
    a=real_schedule(rows,steps,42)
    assert a==real_schedule(rows,steps,42)
    flat=[i for b in a for i in b]
    assert len(flat)==steps*4
    assert np.bincount(flat,minlength=n).tolist()==[steps*4//n]*n

def test_reject_synthetic_and_overlaps():
    ds=Dummy()
    rows=[row_at(ds,i*25+8) for i in range(16)]
    bad=[dict(r) for r in rows]
    bad[0]["device"]="S01"
    with pytest.raises(ValueError):
        real_schedule(bad,16,42)
    bad=[dict(r) for r in rows]
    bad[-1]=row_at(ds,9)
    with pytest.raises(ValueError):
        real_schedule(bad,16,42)

def test_reject_nonfit_and_wrong_cohort():
    ds=Dummy()
    rows=[row_at(ds,i*25+8) for i in range(16)]
    bad=[dict(r) for r in rows]
    bad[0]["partition"]="validation"
    with pytest.raises(ValueError):
        real_schedule(bad,16,42)
    with pytest.raises(ValueError):
        expanded_rows(ds,rows[:-1])
