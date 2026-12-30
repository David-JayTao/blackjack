#include "engine.hpp"
#include <memory>
vector<unique_ptr<World>> envs;
vector<Bids> bids;
extern "C" void setup(int n){
 initall();envs.resize(n);bids.resize(n);
}
void readout(int j,float *out){
 auto &w=*envs[j];
 w.gateset();auto o=w.obs();
 auto x=o.features();bids[j]=o.b;
 copy(x.begin(),x.end(),out+j*(A+D));
 copy(o.b.begin(),o.b.end(),out+j*(A+D)+D);
}
extern "C" void start_batch(int seed,float *out){
 for(int j=0;j<(int)envs.size();j++){
   auto s=seed+j;
   mt19937 r(700000000u+s);
   int k=trainkind(r);int split=1+r()%2;
   envs[j]=make_unique<World>(s,k,split);
   try{envs[j]->prefix();readout(j,out);}
   catch(int){envs[j].reset();fill_n(out+j*(A+D),A+D,0.f);}
 }
}
extern "C" void play_batch(const int *a,float *out,float *res){
 for(int j=0;j<(int)envs.size();j++){
   if(!envs[j]){res[j]=-1;continue;}
   auto &w=*envs[j];
   try{
     assert(a[j]>=0&&a[j]<A);
     w.playbet(bids[j][a[j]]);
     if(w.g.t>100)res[j]=w.rank();
     else readout(j,out);
   }catch(int){envs[j].reset();res[j]=-1;}
 }
}
