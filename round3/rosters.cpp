#include "engine.hpp"
// Only opponent parameters, never a card or NumPy state.
int main(int argc,char **argv){
 int k=atoi(argv[1]),count=atoi(argv[2]);
 for(int j=0;j<count;j++){
   World w(580000000+100000*k+j,k,3);
   for(int i=0;i<6;i++)if(i!=w.who()){
      auto b=w.g.seats[i];
      cout<<b.type<<' '<<b.start<<' '<<b.target<<' '<<b.limit<<' '<<w.role[i]<<' ';
   }
   cout<<'\n';
 }
}
