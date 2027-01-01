"""Unmodified official game loop, with offline seed and telemetry adapters."""
from collections import Counter
import hashlib
import math
import time

import numpy as np
import blackjack as official

from .adapters import make
from .design import RULES, rng


class ShoeEmpty(RuntimeError):
    pass


class TapeDeck:
    """Uniformly permute the physical multiset on each reset."""
    def __init__(self, sets, seed):
        self.card_sets=sets
        self.cards=np.tile(np.arange(52,dtype=np.int64),sets)
        self.rng=rng(seed,142)
        self.resets=0

    def reset(self):
        self.order=self.rng.permutation(self.cards).tolist()
        self.remains=len(self.order)
        self.resets+=1

    def deal(self):
        if not self.remains:
            raise ShoeEmpty
        card=self.order[len(self.order)-self.remains]
        self.remains-=1
        return card


FAST_FACES=tuple(min(10,i%13+1) for i in range(52))
ORIGINAL_CARD=official.analyze_card


def fast_card(cards):
    total=sum(FAST_FACES[c] for c in cards)
    ace=any(FAST_FACES[c]==1 for c in cards)
    if ace and total<=11:
        return total+10,True,True,(len(cards)==2 and total==11)
    return total,total<=21,False,False


def ordinal(chips):
    return 1+sum(v>chips[0] for v in set(chips[1:]))


STAGES=("bet","first_act","act")


def snapshot(x):
    if isinstance(x,np.generic):
        return x.item()
    if isinstance(x,dict):
        return tuple(sorted(((snapshot(k),snapshot(v)) for k,v in x.items()),key=lambda z:repr(z[0])))
    if isinstance(x,(list,tuple)):
        return tuple(map(snapshot,x))
    return x


class AgentTap(official.Player):
    def __init__(self, inner, name, strict=False, profile=False, trace=False):
        self.inner=inner
        self.name=name
        self.strict=strict
        self.profile=profile
        self.trace=trace
        self.times={s:[] for s in STAGES}
        self.bal=0
        self.actions=Counter()
        self.drawdown=0.
        self.routes=Counter()
        self.plays=Counter()
        self.log=[]
        self.t=0

    def act(self,o):
        stage=o["stage"]
        now=time.perf_counter_ns() if self.profile and stage in self.times else None
        result=self.inner.act(o)
        if now is not None:
            self.times[stage].append(time.perf_counter_ns()-now)
        if stage=="meta":
            self.bal=int(o["chips"])
            self.pos=int(o["position"])
            self.peak=self.bal
            self.drawdown=0.
            self.actions.clear()
            self.routes.clear()
            self.plays.clear()
            self.log=[]
            self.t=0
        if stage=="bet":
            self.t+=1
            if self.strict and (not isinstance(result,(int,np.integer,float,np.floating)) or not math.isfinite(result)):
                raise ValueError(f"nonfinite or nonnumeric bid {self.name}")
            if self.strict and int(result)!=result:
                raise ValueError(f"fractional bid {self.name}")
            if hasattr(self.inner,"route"):
                self.routes[(self.t,self.inner.route[-1])]+=1
        if stage in ("first_act","act"):
            if self.strict and result not in (("Double","Continue","Surrender") if stage=="first_act" else ("Hit","Stand")):
                raise ValueError(f"illegal action {self.name}: {result}")
            self.actions[result]+=1
            if stage=="first_act" and hasattr(self.inner,"play_route"):
                self.plays[(self.t,self.inner.play_route[-1])]+=1
        if stage=="finish":
            self.bal+=int(o["chips"])
            self.peak=max(self.peak,self.bal)
            self.drawdown=max(self.drawdown,(self.peak-self.bal)/max(1,self.peak))
        if self.trace:
            self.log.append((self.t,stage,snapshot(result),snapshot(o),self.bal))
        return result


class Probe(official.BlackJack):
    """Read completed rounds from the environment. No data flows back to agents."""
    def __init__(self, players, rules, watched):
        super().__init__(players,*rules)
        self.watched=watched
        self.series=[]
        self.peak={}
        self.positions=None

    def _save(self):
        chips=self.position_chips
        score=chips+self.pos_rank
        first=set(int(v) for v in score)
        row={}
        for i in self.watched:
            pos=self.player_position[i]
            c=int(chips[pos])
            self.peak[i]=max(c,self.peak.get(i,self.chips))
            rank=1+sum(v>score[pos] for v in first)
            wager=int(self.opening_state.get(f"bet_{pos}",0))
            h=self.history_info.get(pos,[])
            labels=[x[0] for x in h]
            if h and h[0][0]=="Double":
                labels=labels[:1]
            row[i]=[c,rank,wager,wager/max(1,self.previous[i]),
                (self.peak[i]-c)/max(1,self.peak[i]),int(c<=0),
                labels.count("Double"),labels.count("Surrender"),labels.count("Hit"),
                labels.count("Stand"),c-self.previous[i],int(self.previous[i]>0)]
        self.series.append(row)

    def deal_opening(self):
        if hasattr(self,"opening_state"):
            self._save()
        self.previous={i:int(self.position_chips[self.player_position[i]]) for i in self.watched}
        super().deal_opening()

    def run(self):
        r=super().run()
        if hasattr(self,"opening_state"):
            self._save()
        while len(self.series)<self.rounds:
            self.series.append({i:[r[0],r[1],0,0,r[4],r[5],0,0,0,0,0,0]
                                for i,r in self.series[-1].items()})
        return r


def run(specs,seed,mode="tape",mirror=False,watched=(),strict=False,profile=False,
        trace=False,rules=RULES,fast=True,existing=None,future=None,inspect_board=None):
    # Use independent seed mapping for positions and deck shuffles.
    pos_seed=int(rng(seed,121).integers(2**32,dtype=np.uint32))
    if mode=="native":
        # Preserve NumPy's unmodified random choice and permutation API.
        assert not mirror
    policy_seed=int(rng(seed,122).integers(2**32,dtype=np.uint32))
    np.random.seed(policy_seed)
    perm=np.random.RandomState(pos_seed).permutation(len(specs))
    order=np.arange(len(specs))
    if mirror:
        order=np.argsort(perm)[len(specs)-1-perm]
    if existing is None:
        original=[make(s,i) for i,s in enumerate(specs)]
    else:
        original=existing
    players=[original[i] for i in order]
    needs_probe=strict or profile or trace or bool(watched)
    if needs_probe:
        players=[AgentTap(p,specs[i].name,strict,profile,trace) for i,p in zip(order,players)]
    indices=tuple(int(np.flatnonzero(order==j)[0]) for j in watched)
    board=Probe(players,rules,indices) if watched else official.BlackJack(players,*rules)
    if mode=="tape":
        board.deck=TapeDeck(rules[0],seed)
    if inspect_board is not None:
        inspect_board(board)
    if future is not None:
        assert mode=="tape"
        after,draw_seed,*stage=future
        deal=board.deal_opening
        play=board.player_act
        turn=0
        # Replace only the undrawn suffix. The agent never receives a deck
        # handle, card counts, seed, or snapshot through this adapter.
        def repack():
            deck=board.deck
            off=len(deck.order)-deck.remains
            deck.rng=rng(draw_seed,772)
            deck.order[off:]=deck.rng.permutation(deck.order[off:]).tolist()
        def repacked_opening():
            nonlocal turn
            turn+=1
            if turn==after and not stage:
                repack()
            deal()
        def repacked_play(history,player,pos):
            if turn==after and player is players[0]:
                repack()
            return play(history,player,pos)
        board.deal_opening=repacked_opening
        if stage:
            board.player_act=repacked_play
    np.random.seed(pos_seed)
    old=official.analyze_card
    if fast:
        official.analyze_card=fast_card
    try:
        rank=board.run()
    except ValueError as exc:
        if mode=="native" and not board.deck.remains and "probabilities" in str(exc):
            raise ShoeEmpty from exc
        raise
    finally:
        official.analyze_card=old
    index=np.argsort(order)
    cash=[int(board.position_chips[board.player_position[i]]) for i in index]
    positions=[int(board.player_position[i]) for i in index]
    if needs_probe:
        assert [p.bal for p in (players[i] for i in index)]==cash,(seed,positions)
    details={"rank":[int(rank[i]) for i in index],"cash":cash,"pos":positions,
             "players":[players[i] for i in index], "mirror":int(mirror)}
    if watched:
        details["series"]={j:[r[i] for r in board.series] for j,i in zip(watched,indices)}
    return details


def trace_hash(result):
    return hashlib.sha256(repr((result["rank"],result["cash"],result["pos"],
                          [p.log for p in result["players"]])).encode()).hexdigest()

