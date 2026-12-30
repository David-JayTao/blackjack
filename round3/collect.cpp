#include "engine.hpp"
struct Row { X x;float action,outcome[A],price[A],key; };
static_assert(sizeof(Row)==4*(D+2+2*A));
int main(int argc,char** argv){
  initall();int start=atoi(argv[1]),n=atoi(argv[2]);
  assert(n>0&&start>=0&&start+n<=2000000);
  for(int j=start;j<start+n;j++)try{
    int seed=401000000+j;
    mt19937 r(777000000u+j);
    int k=trainkind(r),split=int(r()%2)+1;
    World w(seed,k,split);w.prefix();
    int style=int(r()%8);
    Row rows[T]{};
    for(int s=0;s<T;s++){
      w.gateset(); auto o=w.obs();auto &z=rows[s];
      z.x=o.features();z.key=w.g.key();
      int a=behavior(o,style,r);
      z.action=a;
      for(int h=0;h<A;h++){
        z.price[h]=o.b[h];
        int prev=0;while(prev<h&&o.b[prev]!=o.b[h])prev++;
        if(prev!=h){z.outcome[h]=z.outcome[prev];continue;}
        auto b=w;b.playbet(o.b[h]);b.continuation();
        z.outcome[h]=b.rank();
      }
      w.playbet(o.b[a]);
    }
    assert(w.rank()==rows[T-1].outcome[int(rows[T-1].action)]);
    if(fwrite(rows,sizeof rows,1,stdout)!=1)return 3;
  }catch(int){cerr<<"shoe_empty,"<<j<<endl;}
}
