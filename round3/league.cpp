#include "policies.hpp"
// All policies see only their own histories. Each table game uses a distinct ID.
struct Opp {Seat s{};int learner=0;};
struct Score {int sum=0,place=0; int stages[5]{}; bool sole=false;};
const int block=1000000;
array<Opp,30> roster(int k,mt19937 &r){
  array<Opp,30> pop{};
  auto rnd=[&](int n){return int(r()%n);};
  for(int i=1;i<30;i++){
    auto &z=pop[i];int start=83+rnd(17);
    if(k==0){
     if(i<=12)z.s={0,start};
     else if(i<=19)z.s={i%2?4:5,start};
     else if(i<=26)z.s={3,start,1020+rnd(400),30+rnd(71)};
     else z.s={1,1,1+rnd(30)};
    }else if(k==1){
      if(i<=7)z.learner=1;
      else if(i<=11)z.learner=2;
      else if(i<=14)z.learner=3;
      else if(i<=17)z.learner=4;
      else if(i<=25)z.s={0,88+rnd(13)};
      else z.s={4+rnd(2),86+rnd(15)};
    }else if(k==2){
      if(i<=3)z.s={2};
      else if(i<=8)z.s={1,1,i==4?1:2+rnd(34)};
      else if(i<=11)z.s={6,1,16+rnd(70)};
      else if(i<=18)z.s={3,80+rnd(21),1020+rnd(620),10+rnd(91)};
      else if(i<=22)z.s={0,start};
      else if(i<=26)z.learner=1;
      else z.learner=2+rnd(3);
    }else if(k==3){
      if(i<=9)z.s={0,76+rnd(14)};
      else if(i<=14)z.s={3,96+rnd(5),1020+rnd(100),15+rnd(55)};
      else if(i<=18)z.s={5,78+rnd(16)};
      else if(i<=23)z.learner=1;
      else if(i<=26)z.learner=5;
      else z.learner=6;
    }
  }
  return pop;
}
Score league(int base,int k,int trial,const PlayerSpec& spec,const vector<PlayerSpec>& agents){
 mt19937 rng(1200000000u+base+block*k+trial);
 auto pop=roster(k,rng);
 int ids[30],sums[30]{};
 iota(ids,ids+30,0);shuffle(ids,ids+30,rng);Score res;
 for(int r=0;r<5;r++){
   stable_sort(ids,ids+30,[&](int a,int b){return sums[a]<sums[b];});
   int before=sums[0];
   for(int tab=0;tab<5;tab++)for(int j=0;j<20;j++){
      int seed=base+k*block+trial*500+r*100+tab*20+j;
      World w(seed,8,3);
      auto &g=w.g;
      int idx[6];copy(ids+tab*6,ids+tab*6+6,idx);shuffle(idx,idx+6,rng);
      const PlayerSpec *agent[6]{};
      for(int i=0;i<6;i++){
        auto &z=pop[idx[i]];
        g.seats[i]=z.s;
        if(idx[i]==0){g.hero=i;agent[i]=&spec;}
        else if(z.learner)agent[i]=&agents[z.learner-1];
      }
      w.prefix();
      while(g.t<=100){
        for(int i=0;i<6;i++)if(agent[i]&&!g.out[i]){
          auto &p=*agent[i];
          g.watchAt[i]=p.wat;
          if(gate(g.t))w.mode[i]=lookup(g.view[i].key(i,g.cash[i],g.t,g.prev));
          if(p.name=="U")g.forced[i]=g.view[i].bid(i,g.cash[i],g.t,g.prev,w.mode[i]);
          else{
             Snapshot o(i,g.cash[i],g.t,w.mode[i],g.prev,g.view[i]);
             g.forced[i]=p.choose(o);
          }
        }
        int me=g.hero;
        g.step(idx[me]==0?spec.lower:1,idx[me]==0?spec.end:1);
      }
      for(int i=0;i<6;i++)sums[idx[i]]+=g.rank(i);
   }
   res.stages[r]=sums[0]-before;
 }
 res.place=1;res.sum=sums[0];res.sole=true;
 for(int i=1;i<30;i++){res.place+=sums[i]<res.sum;if(sums[i]<=res.sum)res.sole=false;}
 return res;
}
int main(int argc,char**argv){
  int base=atoi(argv[1]),k=atoi(argv[2]),first=atoi(argv[3]),n=atoi(argv[4]);
  assert(k>=0&&k<4&&first+n<=2000);initall();
  vector<PlayerSpec> agents,spec;
  for(string nm:{"U","smc","sdd","spp","Sym_100","end"})agents.emplace_back(nm);
  for(int i=5;i<argc;i++)spec.emplace_back(argv[i]);
  for(int j=first;j<first+n;j++){
    ostringstream line;
    try{
       for(int i=0;i<int(spec.size());i++){
         auto z=league(base,k,j,spec[i],agents);
         line<<k<<","<<j<<","<<argv[5+i]<<","<<z.sum<<","<<z.place<<","<<int(z.sole);
         for(int y:z.stages)line<<","<<y;
         line<<"\n";
       }
       cout<<line.str()<<flush;
    }catch(int){cerr<<"shoe_empty,"<<k<<","<<j<<'\n';}
  }
}
