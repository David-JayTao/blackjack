#include "engine.hpp"
#include "targets.hpp"
int main(int argc,char**argv){
 initall();
 int first=atoi(argv[1]),N=atoi(argv[2]);
 for(int j=first;j<first+N;j++)try{
   mt19937 rng(989000000u+j);
   int k=trainkind(rng);int split=1+rng()%2;
   World w(445000000+j,k,split);
   w.prefix();int m=rng()%12;
   int t=m<6?100:m<9?99:93+rng()%6;
   int style=rng()%2==0?0:rng()%8;
   while(w.g.t<t){w.gateset();auto a=w.obs();w.playbet(a.b[behavior(a,style,rng)]);}
   w.gateset();auto o=w.obs();Targets z(o);
   vector<array<float,F+5>> rows;
   int def=0;
   for(int b:z.bids){
      auto q=w;q.playbet(b);q.continuation();int r=q.rank();
      if(b==1){def=r;continue;}
      auto x=z.features(b);array<float,F+5>row;
      copy(x.begin(),x.end(),row.begin());
      row[F]=def-r;row[F+1]=float(j);row[F+2]=b;row[F+3]=o.b[o.inc];row[F+4]=def;
      rows.push_back(row);
   }
   if(fwrite(rows.data(),sizeof(array<float,F+5>),rows.size(),stdout)!=rows.size())return 5;
 }catch(int){cerr<<"shoe_empty,"<<j<<'\n';}
}
