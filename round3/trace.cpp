#define R3_TRACE
#include "policies.hpp"
int main(){
 initall();tracing=true;
 PlayerSpec policy("lite");
 for(int j=0;j<440;j++){
   int seed=570000000+j;
   World w(seed,j%22,3);auto &g=w.g;
   printf("%d,%d,",seed,w.who());
   for(int i=0;i<6;i++){
     auto b=g.seats[i];
     printf("%d %d %d %d %d ",b.type,b.start,b.target,b.limit,w.role[i]);
   }
   printf(",");
   w.prefix();finish(w,policy);
   printf(",");
   for(int i=0;i<6;i++)printf("%d ",g.rank(i));
   puts("");
 }
}
