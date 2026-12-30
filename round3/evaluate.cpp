#include "policies.hpp"
// paired replacement on the same randomized seats and prefixes
int main(int argc,char**argv){
 initall();int offset=atoi(argv[1]),k=atoi(argv[2]),n=atoi(argv[3]);
 assert(k>=0&&k<30&&n<=100000);
 vector<PlayerSpec> specs;
 cout<<"seed,k,pos";
 for(int j=4;j<argc;j++){specs.emplace_back(argv[j]);cout<<","<<argv[j]<<"_r,"<<argv[j]<<"_c";}
 cout<<endl;
 for(int i=0;i<n;i++)try{
   int seed=offset+100000*k+i;
   World base(seed,k,3);base.prefix();
   ostringstream line;line<<seed<<","<<k<<","<<base.who();
   for(auto &p:specs){
      World w=base;finish(w,p);
      line<<","<<w.rank()<<","<<w.g.cash[w.who()];
   }
   cout<<line.str()<<'\n';
 }catch(int){cerr<<"shoe_empty,"<<offset+100000*k+i<<endl;}
}
