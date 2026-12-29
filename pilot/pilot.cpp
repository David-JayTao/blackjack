#include <string>
// Offline six-seat research simulator only. No competition submission code.
// face 1..10, positive soft via bit 32, dealer result 0=bust 1..5=17..21.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <cstdlib>
#include <vector>
using namespace std;
using Dist=array<double,6>;
double cp(int c){return (c==10?4.:1.)/13;}
int pt(int h){return h&31;}
int add(int h,int c){int t=pt(h)+c;bool s=h&32;
 if(c==1&&t<=11)return t+42;
 if(s&&t>21)return t-10;
 return t+(s?32:0);}
bool natural(int h){return h==53;}
Dist p[11];
void expand(int h, double z, Dist &d){
 if(pt(h)>=17){d[pt(h)>21?0:pt(h)-16]+=z;return;}
 for(int a=1;a<=10;a++)expand(add(h,a),z*cp(a),d);
}
enum {ST,HT,DB,SU};
struct State{ double stay,hit,db;};
State V[11][64];
bool ready[11][64];
State solve(int u,int h){
 if(pt(h)>21)return {-1,-1,-2};
 if(ready[u][h])return V[u][h];
 State q{};
 for(int j=0;j<6;j++)q.stay+=p[u][j]*(!j||pt(h)>j+16?1:pt(h)==j+16?0:-1);
 if(pt(h)==21){q.hit=-1;q.db=-2;}
 else for(int c=1;c<=10;c++){auto v=solve(u,add(h,c));q.hit+=cp(c)*max(v.hit,v.stay);q.db+=2*cp(c)*v.stay;}
 ready[u][h]=true;return V[u][h]=q;
}
void init(){
 for(int u=1;u<=10;u++){
  for(int v=1;v<=10;v++)if(u*v!=10||u+v!=11)
    expand(add(add(0,u),v),cp(v)/(1-(u==1?cp(10):u==10?cp(1):0)),p[u]);
  for(int i=4;i<=21;i++){solve(u,i);if(i>=12)solve(u,32+i);}
 }
 assert(abs(V[6][50].db-.381506482)<1e-7);
}
int policy(int u,int h,int b,int cash,bool first,bool ta){
 int t=pt(h);bool s=h>=32;
 if(t>=21)return ST;
 if(ta){
  if(first){
   if(2*b<=cash&&(s?(t>=13&&t<=18&&u>=4&&u<=6):((t==9&&u>=3&&u<=6)||(t==10&&u>=2&&u<=9)||(t==11&&u>=2))))return DB;
   if(!s&&((t==16&&(u==1||u>=9))||(t==17&&u==1)))return SU;
  }
  return (s?(t>=19||(t==18&&u>=2&&u<=6)):(t>=17||(t>=13&&u>=2&&u<=6)))?ST:HT;
 }
 auto q=V[u][h];double v=max(q.stay,q.hit);
 if(first&&cash>=b*2&&q.db>v)return DB;
 if(first&&-int(b/2)>=b*v)return SU;
 return q.stay>=q.hit?ST:HT;
}
struct Hand{
 int b=0,h=0;bool bj=false,dbl=false,sur=false;
 int delta(int j)const{
  if(j==6)return bj?0:-b;
  if(sur)return -(b/2);
  if(bj)return 3*b/2;
  int t=pt(h),a=dbl?b*2:b;
  return t>21?-a:!j||t>16+j?a:t==16+j?0:-a;
 }
};
struct Belief{
 double m=1000,var=0,power=1;
 int last=1;
 void record(const Hand&h,int u,int d){
  // d=-1 when our player has not seen dealer_card. Opponent actions known next bet.
  last=h.b;power=.8*power+.2*h.b*h.b;
  if(d>=0)m+=h.delta(d);
  else{
   double a=0,x=0;
   for(int j=0;j<6;j++){double v=h.delta(j);a+=p[u][j]*v;x+=p[u][j]*v*v;}
   m+=a;var+=max(0.,x-a*a);
  }
 }
};
struct Forecast{
 int k=0;double m[5],s[5];
 void set(const Belief& e, int n){
  double risk=.72*e.last+.28*sqrt(e.power);
  m[k]=e.m+(e.last==1?.12:0)*n;
  s[k++]=sqrt(1+e.var+n*risk*risk);
 }
 double val(double x) const{
  double v=0;for(int i=0;i<k;i++){double t=(x-m[i])/s[i];v+=.5+.5*tanh(.86*t);}return v;
 }
 // best chord of sampled terminal utility across current bankroll
 int bet(int c,int n)const{
  if(c<3||!k)return 1;
  double left[50],right[50],a[50],b[50];int l=0,r=0;
  auto point=[&](int x){if(x<2||x==c||x>c*(1<<min(n,4)))return;
   if(x<c){left[l]=x;a[l++]=val(x);}else{right[r]=x;b[r++]=val(x);}};
  point(2);
  for(int i=0;i<k;i++)for(double z:{-1.,0.,.5,1.,1.5,2.,2.75,3.5})point(int(ceil(m[i]+z*s[i])));
  double best=val(c)+.014;
  int bet=1;
  for(int i=0;i<l;i++)for(int j=0;j<r;j++){
   double x=c-left[i],y=right[j]-c;
   double gain=(y*a[i]+x*b[j])/(x+y);
   if(gain>best){best=gain;bet=int(min(x,y));}
  }
  return bet;
 }
};
// Single-hand terminal approximation. Conditional on this same dealer outcome,
// count the number of opponents finishing higher. Ties among opponents ignored in planning.
struct Last {
 double w[6][3],dbl[6][3],su=0,q[64];int act[64],u;
 double stay(int h,bool doubled){
  double z=0;
  for(int d=0;d<6;d++){
   int t=pt(h);
   int i=t>21?0:(!d||t>16+d)?2:t==16+d?1:0;
   z+=p[u][d]*(doubled?dbl[d][i]:w[d][i]);
  }return z;
 }
 double best(int h){
  if(pt(h)>21)return stay(h,false);
  if(act[h]>=0)return q[h];
  double s=stay(h,false),hit=-10;
  if(pt(h)<21){hit=0;for(int c=1;c<=10;c++)hit+=cp(c)*best(add(h,c));}
  act[h]=(hit>s+1e-10)?HT:ST;
  return q[h]=max(hit,s);
 }
 int choose(int up,int c,int b,int h,const Hand* pub,const Belief* es,int hero){
  u=up;fill(act,act+64,-1);
  if(natural(h))return ST;
  for(int d=0;d<6;d++){
   auto utility=[&](int x){
    double z=0;
    for(int i=0;i<6;i++)if(i!=hero&&pub[i].b){
     // seated later: only initial hand known, assume stand
     double diff=x-es[i].m-pub[i].delta(d);
     z+=es[i].var<1e-7?(diff>=0?1.:0.):.5+.5*tanh(.86*(diff+.5)/sqrt(es[i].var));
    }
    return z+1.e-7*x;
   };
   for(int r=-1;r<=1;r++){
    w[d][r+1]=utility(c+r*b);dbl[d][r+1]=utility(c+2*r*b);
   }
   su+=p[u][d]*utility(c-b/2);
  }
  double v=best(h);int a=act[h];
  if(c>=2*b){double x=0;for(int f=1;f<=10;f++)x+=cp(f)*stay(add(h,f),true);
   if(x>v+1e-10){v=x;a=DB;}}
  if(su>v+1e-10)a=SU;
  return a;
 }
};
bool tracing=false;
struct Shoe{
 mt19937 g;int deck[312],left=0;
 void reset(){for(int i=0;i<312;i++)deck[i]=min(10,i%13+1);left=312;}
 int pick(){if(left==0)throw 1;int j=uniform_int_distribution<int>(0,left-1)(g);
 int c=deck[j];deck[j]=deck[--left];if(tracing)putchar(64+c);return c;}
};
struct Bot{
 int base,start,goal;
 int bid(int c,int t)const{
  if(base==0)return 1; if(goal)return t>=start?max(1,min(goal-c,c-1)):1;
  return min(c,base>0?base:base==-1?100:max(1,c/(-base)));
 }
};
const char* names[]={"one","twelve","ta","mix","rush","same","wide","silent","peers","varied"};
Bot bot(int kind,int i){
 switch(kind){
 case 0:return {1};
 case 1:return {12};
 case 2:return {-1};
 case 3:return {array<int,5>{1,5,25,-25,-1}[i]};
 case 4:return {1,87,1050};
 case 5:return {1,93,1150};
 case 6:return {1,78+i*5,1070+60*i};
 case 7:return {1,98,1070+30*i};
 case 8:return {0,90+i*2,0};
 default:if(i<2)return {0,89+i*5,0};
  if(i==2)return {1,95,1220};
  if(i==3)return {-1};
  return {5};
 }
}
struct Result{int rank,cash;double error;};
Result run(int seed,int kind,int mode,int start){
 Shoe shoe;shoe.g.seed(seed);shoe.reset();
 array<int,6> order={0,1,2,3,4,5};shuffle(order.begin(),order.end(),shoe.g);
 Bot opp[6]{};int hero=-1;
 for(int i=0;i<6;i++)if(order[i]==0)hero=i;else opp[i]=bot(kind,order[i]-1);
 if(tracing){for(int i:order)printf("%d",i);printf(",");}
 int bal[6],score[6]={};fill(bal,bal+6,1000);bool live[6];fill(live,live+6,true);
 Belief track[6][6]; Belief *belief=track[hero]; bool seen_prev[6];fill(seen_prev,seen_prev+6,true);
 double error=0;
 for(int t=1;t<=100;t++){
  int c=bal[hero],n=101-t; Hand hand[6]{};
  int mybet=1;
  if(t>=start&&c>0){
   Forecast f;
   for(int i=0;i<6;i++)if(i!=hero&&seen_prev[i])f.set(belief[i],n);
   mybet=mode==0?max(1,min(1150-c,c-1)):f.bet(c,n);
  }
  if(mode>=4)mybet=max(1,min(mybet,c-2*n));
  int u,d,maxb=0;
  for(int i=0;i<6;i++)if(live[i]){
   auto &h=hand[i];h.b=i==hero?min(c,mybet):min(bal[i],opp[i].bid(bal[i],t));
   if(i!=hero&&opp[i].base==0){
    Forecast view;for(int a=0;a<6;a++)if(a!=i&&seen_prev[a])view.set(track[i][a],n);
    h.b=min(bal[i],t>=opp[i].start?view.bet(bal[i],n):1);
   }
   if(i!=hero)maxb=max(maxb,h.b);
   int first_card=shoe.pick();h.h=add(add(0,first_card),shoe.pick());
   h.bj=natural(h.h);
  }
  u=shoe.pick();int deal=add(add(0,u),shoe.pick());
  if(natural(deal))d=6;
  else{
   for(int i=0;i<6;i++)if(live[i]){
    auto &h=hand[i];bool first=true;
    bool final=i==hero&&mode>=3&&t==100;
    Last last{};
    while(true){
     int a=policy(u,h.h,h.b,bal[i],first,opp[i].base==-1);
     if(final)a=first?last.choose(u,c,h.b,h.h,hand,belief,hero):last.act[h.h];
     else if(i==hero&&mode>=4&&first&&a==DB&&bal[i]-2*h.b<2*(n-1)+1){
      a=policy(u,h.h,h.b,h.b,first,false);
     }
     else if(i!=hero&&opp[i].base==0&&h.b==1){
      if(a==SU||(a==HT&&pt(h.h)>=12&&h.h<32))a=ST;
     }
     else if(i==hero&&mode>=2&&h.b==1&&maxb>=5){
      if(a==SU||(a==HT&&pt(h.h)>=12&&h.h<32))a=ST;
     }
     if(a==SU){h.sur=true;break;}
     if(a==ST)break;
     h.h=add(h.h,shoe.pick());first=false;
     if(a==DB){h.dbl=true;break;}
     if(pt(h.h)>21)break;
    }
   }
   while(pt(deal)<17)deal=add(deal,shoe.pick());
   d=pt(deal)>21?0:pt(deal)-16;
  }
  bool observed=d==6||(!hand[hero].sur&&pt(hand[hero].h)<=21);
  for(int i=0;i<6;i++)if(live[i]){
   bal[i]+=hand[i].delta(d);
   if(i!=hero&&hand[i].b)belief[i].record(hand[i],u,observed?d:-1);
   if(kind>=8)for(int j=0;j<6;j++)if(j!=hero&&j!=i&&opp[j].base==0&&hand[i].b)
     track[j][i].record(hand[i],u,(d==6||(!hand[j].sur&&pt(hand[j].h)<=21))?d:-1);
   seen_prev[i]=true;
   if(d!=6&&bal[i]<=0){live[i]=false;score[i]=t-101;}
  }else seen_prev[i]=false;
  if(t==92)for(int i=0;i<6;i++)if(i!=hero)error+=abs(bal[i]-belief[i].m)/5;
  if(d!=6&&shoe.left<=60)shoe.reset();
 }
 for(int i=0;i<6;i++)score[i]+=bal[i];
 int r=1;for(int i=0;i<6;i++)if(score[i]>score[hero]&&find(score,score+i,score[i])==score+i)r++;
 return {r,bal[hero],error};
}
int main(int argc,char** argv){
 init();int N=argc>1?atoi(argv[1]):1000;
 if(argc>2&&string(argv[2])=="trace"){
  tracing=true; for(int k=0;k<10;k++)for(int j=0;j<N;j++)for(int m=0;m<=6;m++){
    printf("%s,%d,%d,",names[k],j,m);
    auto x=run(902018+k*1000+j,k,m,m==5?89:m==6?96:93);
    printf(",%d,%d\n",x.rank,x.cash);
  }
  return 0;
 }
 puts("table,seed,mode,rank,chips,error92");
 int off=argc>2?atoi(argv[2]):0;
 for(int k=0;k<10;k++)for(int j=0;j<N;j++){
  int seed=41400000+off+100000*k+j;Result results[7];try{
  for(int m=0;m<7;m++)results[m]=run(seed,k,m,m==5?89:m==6?96:93);
  }catch(int){fprintf(stderr,"shoe_empty,%s,%d\n",names[k],seed);continue;}
  for(int m=0;m<7;m++){auto a=results[m];
  printf("%s,%d,%d,%d,%d,%.6f\n",names[k],seed,m,a.rank,a.cash,a.error);}
 }
}
