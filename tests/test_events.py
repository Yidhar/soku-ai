from dataclasses import replace
from soku_ai.protocol import Fighter,Frame,Object
from soku_ai.rewards import Detector

def test_counter_only_after_confirmed_graze_in_window():
    p=Fighter();q=Fighter(x=800);o=Object(30,20,3,0,10,10,1,1,1,0)
    def f(t,collision=0,hp=10000):
        return Frame(t,0,(p,replace(q,hp=hp)),(replace(o,collision=collision),))
    d=Detector()
    assert not d.update(f(0),f(1)).graze
    assert d.update(f(1),f(2,6)).graze
    assert not d.update(f(2,6),f(3,6)).graze
    assert d.update(f(3,6),f(4,hp=9900)).counter
    assert not d.update(f(4,hp=9900),f(5,hp=9800)).counter
    assert d.update(f(8),f(9,6)).graze
    assert not d.update(f(22),f(23,hp=9800)).counter
def test_round_and_combo_boundaries():
    p=Fighter(hits=4,damage=1200);q=Fighter(hp=90)
    prev=Frame(8,2,(p,q));cur=Frame(9,2,(replace(p,hits=0),replace(q,hp=0)))
    e=Detector().update(prev,cur)
    assert (e.result,e.combo_end,e.dealt)==(1,1200,90)
