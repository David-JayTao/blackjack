"""Small deterministic checks. Run directly under Python 3.12."""
from player import *
from math import isclose


def main():
    for up in range(1,11):
        p = distribution(up)
        assert isclose(sum(p),1)
        for t in range(4,22):
            assert isclose(stand(t,up),sum(v*(1 if not j or j+16<t else 0 if j+16==t else -1)
                           for j,v in enumerate(p)),abs_tol=1e-10)
    assert all(abs(x-y)<1e-8 for x,y in zip(values(18,True,6),(.283443916,.190753241,.381506482)))
    assert deltas((0,9),5,[])[0]==7
    assert deltas((6,8),5,[('Surrender',16)])[0]==-2
    assert deltas((6,8),5,[('Double',2),('Stand',19)])==[10,10,10,0,-10,-10,-5]
    for b,target in [(1,.12716403922),(100,-.9935738412)]:
        total=0
        for x,i in CARDS:
            for y,j in CARDS:
                for up,k in CARDS:
                    bj={x,y}=={1,10}
                    q={1:4/13,10:1/13}.get(up,0.)
                    v=(3*b//2 if bj else max(b*max(values(*add(*add(0,False,x),y),up)), -(b//2)))
                    total += i*j*k/13**3*((1-q)*v-q*b*(not bj))
        assert abs(total-target)<1e-8,(total,target)
    for lo,want in [(1010,'Continue'),(1310,'Double')]:
        opponents=[(Estimate(lo+20*i),[1,1,1,0,-1,-1,-1]) for i in range(5)]
        action,plan=last_policy(6,1200,100,(18,True),opponents)
        assert action==want
        if lo==1010:
            assert plan[18,True]=='Stand'
    print('DP, settlement and endgame checks passed')


if __name__=='__main__':
    main()
