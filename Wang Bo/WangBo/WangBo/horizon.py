"""Late risks, using the last published money estimates only."""
import math
from . import tells_agent

VARIANT='Horizon'


class Agent(tells_agent.Agent):
    def bet(self):
        c=self.cash
        if self.t==100 and c>0 and VARIANT in ('Cushion','Cloud','Weigh'):
            from .frontier import final_price
            return int(final_price(self,VARIANT))
        b=super().bet()
        if c<=1 or not 93<=self.t<=99 or b==1:return b
        peers=[(q,self.est[q]) for q,(_,price) in self.prev.items() if price>0]
        if len(peers)<2:return b
        if VARIANT=='Quiet' and self.t<=97:
            quiet=sum(900<=e.mu<=1150 and (self._tape[0,:92,q]==1).sum()>=89 and e.last<5 for q,e in peers)
            if quiet>=4:
                return int(min(b,max(1,(c-930)//2)))
        if VARIANT=='Horizon' and self.t>=98:
            target=sorted((max(1,e.mu+.45*math.sqrt(e.var)) for q,e in peers),reverse=True)[1]
            if self.t==98 and target<=1.95*c:
                return int(min(b,max(1,.32*c)))
            if self.t==99 and c<target<=1.85*c:
                # In the static-target approximation a single loss still
                # leaves enough for a regular win on the last hand.
                return int(min(b,max(1,c-math.ceil(.52*target))))
        return b

    def act(self,obs):
        if (obs['stage']=='first_act' and VARIANT=='Swerve' and self.t in (98,99)
                and self.b>=max(150,.18*self.cash) and self.hand[0]!=21):
            from .outcomes import final
            move,self.end=final(self,obs)
            return move
        return super().act(obs)

