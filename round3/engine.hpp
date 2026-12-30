#include "build/env.hpp"
#include <numeric>
#include <cstring>
#include <cstdint>
#include <stdexcept>
using namespace std;
constexpr int A=7,D=56,T=8;
using X=array<float,D>;
using Bids=array<int,A>;
constexpr int gates[]={93,97,100};
bool gate(int t){return t==93||t==97||t==100;}
void initall(){
 init();
 ifstream f("train/policy.txt");
 int k,a;
 while(f>>k>>a)table[k]=a;
 assert(table.size()==17);
 // All subsequent work is single-threaded per process.
}
struct Snapshot {
 int seat,c,t,inc;
 const bool *prev;
 const View &v;
 Forecast f;
 Bids b{};
 X obs{};
 Snapshot(int i,int bal,int time,int mode,const bool *mask,const View &view):
   seat(i),c(bal),t(time),inc(mode),prev(mask),v(view),f(v.project(i,101-time,mask)){
   int n=101-t;
   int gap=10000000;vector<double> hi,mid;
   auto cap=[&](int a){return max(1,min(a,c-2*n));};
   int m4=cap(f.bet(c,n));
   b.fill(1);b[0]=m4;
   if(f.k){
     double top=-1e12;
     for(int j=0;j<f.k;j++){
       hi.push_back(f.m[j]+.75*f.s[j]);
       mid.push_back(f.m[j]+.10*f.s[j]);
       top=max(top,f.m[j]+.40*f.s[j]);
       int x=ceil(f.m[j]+.25*f.s[j])-c;
       if(x>0)gap=min(gap,x);
     }
     sort(hi.begin(),hi.end());sort(mid.begin(),mid.end());
     b[2]=cap(max(m4,int(ceil(hi[(3*f.k-1)/4]))-c));
     b[3]=cap(gap==10000000?1:min(gap,(c+3)/4));
     b[4]=cap(int(ceil(top))+2-c);
     // choose the best symmetric one-step gamble based on a smoothed forecast
     int opt=1;
     double best=f.val(c)+.014;
     auto trybet=[&](int z){
         z=cap(z);if(z==1)return;
         double val=.49*f.val(c+z)+.51*f.val(c-z);
         if(val>best){best=val;opt=z;}
     };
     for(int j=0;j<f.k;j++) for(double z:{.0,.8,2.})
       trybet(int(ceil(f.m[j]+z*f.s[j]))-c);
     b[5]=opt;
     b[6]=cap(int(ceil(mid[f.k/2]))+3-c);
   }
 }
 X features()const{
   X x{};int count=0;
   auto put=[&](double z){x.at(count++)=float(z);};
   auto logx=[](double z){return copysign(log1p(abs(z))*.16,z);};
   auto sat=[](double z){return z/(1+abs(z));};
   int n=101-t,front=0,hot=0,ones=0,id=0;
   double low=1e5,high=1e5,maxvar=0,pwmax=0;
   vector<array<double,5>> peers;
   for(int i=0;i<6;i++)if(i!=seat&&prev[i]){
     auto &e=v.e[i];double d=e.m-c,sd=sqrt(e.var),power=sqrt(e.power);
     if(d>0){front++;high=min(high,d);}else low=min(low,-d);
     hot+=e.last>=5;ones+=e.last==1;pwmax=max(pwmax,power);maxvar=max(maxvar,sd);
     peers.push_back({d, double(e.last),power,sd,f.s[id++]});
   }
   sort(peers.begin(),peers.end());
   put((n-1.)/7);put(n==1);put(n<=2);put((seat-2.5)/2.5);
   put(logx(c-1000));put(sat((c-1010.)/20));put(f.k*.2);put(front*.2);
   put(hot*.2);put(ones*.2);put(logx(low));put(logx(high));
   put(min(1.,v.age/8.));put(logx(v.longbet));put(logx(pwmax));put(logx(maxvar));
   for(int j=1;j<=4;j++)put(logx(v.recent[(t-j)%5]));
   for(int k=0;k<4;k++)put(k==inc);
   for(int k=0;k<A;k++)put(logx(b[k]-1));
   for(int j=0;j<5;j++){
     if(j>=f.k){for(int k=0;k<5;k++)put(0);continue;}
     auto [d,z,y,sd,scale]=peers[j];
     put(logx(d));put(sat(d/(1+scale)));put(logx(z));put(logx(y));put(logx(sd));
   }
   assert(count==D);return x;
 }
};
struct World {
 Game g;
 int role[6]{},mode[6]{};
 int bets[T]{};
 World(int seed,int k,int split):g(seed,k<10?k:8,split){
    mt19937 rnd(1600000000u+uint32_t(seed));
    auto ri=[&](int n){return int(rnd()%n);};
    int j=0;
    for(int i=0;i<6;i++)if(i!=g.hero){
      auto &s=g.seats[i];
      if(k==10){s={0,93};role[i]=1;}
      if(k==11)s={0,79+ri(15)};
      if(k==12)s={0,89+2*j};
      if(k==13)s={0,99};
      if(k>=14){
        int r=ri(100),st=82+ri(18);
        if(k==14){ // synthetic Swiss-like
          if(r<42)s={0,st};
          else if(r<66)s={4+ri(2),st};
          else if(r<90)s={3,st,1020+ri(400),30+ri(71)};
          else s={1,1,1+ri(30)};
        }else if(k==15){ // pure dynamic
          s={r<70?0:4+ri(2),st};
          if(r<32)role[i]=1;
        }else if(k==16){ // mixed fixed and learned players
          if(r<24)s={1,1,1+ri(9)};
          else if(r<39)s={2};
          else if(r<58)s={3,st,1040+ri(500),15+ri(86)};
          else if(r<64)s={6,1,12+ri(60)};
          else {s={0,st};role[i]=r<83;}
        }else if(k==17){ // many different chip targets
          if(r<25)s={1,1,1};
          else if(r<65)s={3,85+ri(16),1015+ri(230),15+ri(81)};
          else s={0,86+ri(15)};
        }else if(k==18){
          if(j==0)s={1,1,1+ri(4)};
          else if(j==1)s={3,97+ri(4),1030+ri(430),55};
          else if(j==2)s={5,90+ri(10)};
          else {s={0,st};role[i]=j==3;}
        }else if(k==19){s={3,88+ri(12),1030+ri(25),50};}
        else if(k==20){s={0,75+ri(15)};role[i]=(j<2);}
        else if(k==21){s={0,96+ri(5)};role[i]=(j==0);}
      }
      j++;
    }
 }
 void prefix(){g.play(93,false);}
 int who()const{return g.hero;}
 int rank()const{return g.rank(who());}
 void gateset(){
   if(gate(g.t))for(int i=0;i<6;i++)if((role[i]==1||i==g.hero)&&!g.out[i])
     mode[i]=lookup(g.view[i].key(i,g.cash[i],g.t,g.prev));
 }
 Snapshot obs()const{
   int i=who();return Snapshot(i,g.cash[i],g.t,mode[i],g.prev,g.view[i]);
 }
 void rivals(){
   for(int i=0;i<6;i++)if(i!=who()&&role[i]==1&&!g.out[i])
     g.forced[i]=g.view[i].bid(i,g.cash[i],g.t,g.prev,mode[i]);
 }
 void playbet(int b,int l=1,int end=1){
   int me=who();bets[g.t-93]=b;
   g.forced[me]=b;rivals();
   g.step(l,end);
 }
 void continuation(){
   while(g.t<=100){gateset();int me=who();playbet(g.view[me].bid(me,g.cash[me],g.t,g.prev,mode[me]));}
 }
};
int trainkind(mt19937& rng){
  int z=rng()%100;
  if(z<40)return int(rng()%10);
  if(z<57)return 10+rng()%4;
  return 14+rng()%4;
}
int behavior(const Snapshot& o,int style,mt19937 &r){
 int a=o.inc;
 if(style==0)return a;
 if(style==1)return 1;
 if(style==2)return 0;
 if(style==3)return r()%A;
 if(style==4)return (r()%100<50)?1:a;
 if(style==5)return (r()%100<60)?a:int(r()%A);
 if(style==6)return (r()%100<65)?1:4;
 return (r()%100<40)?0:3;
}

