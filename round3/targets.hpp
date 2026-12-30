#pragma once
// Candidate return features measured against always betting one chip on this hand.
constexpr int F=51;
using Feat=array<float,F>;
struct Targets {
 const Snapshot &o;
 struct Other{double gap,last,sd,power,race;};
 vector<Other> v;
 vector<int> bids;
 double peak=0,rms=0,unc=0;
 int hot=0,ones=0,ahead=0;
 double lead=-1e4;
 Targets(const Snapshot& obs):o(obs){
   for(int i=0;i<6;i++)if(i!=o.seat&&o.prev[i]){
     auto &e=o.v.e[i];
     auto d=e.m-o.c;lead=max(lead,d);
     v.push_back({d,double(e.last),sqrt(1+e.var),sqrt(e.power),0});
     peak=max(peak,double(e.last));rms=max(rms,sqrt(e.power));unc=max(unc,sqrt(e.var));hot+=e.last>=5;ones+=e.last==1;ahead+=d>0;
   }
   for(auto &z:v)z.race=max(1.,min(double(max(1.,o.c+z.gap-2)),max(0.,lead)-z.gap+3));
   auto insert=[&](int b){
      b=max(1,min(b,o.c-2*(101-o.t)));
      if(find(bids.begin(),bids.end(),b)==bids.end())bids.push_back(b);
   };
   insert(1);for(int a:o.b)insert(a);
   vector<double> level,cover;
   for(auto &z:v){level.push_back(z.gap+z.sd);cover.push_back(z.gap+z.last+z.sd);}
   if(v.empty())return;
   sort(level.begin(),level.end());sort(cover.begin(),cover.end());
   insert(ceil(level.back()+2));insert(ceil(cover.back()+2));
   insert(ceil(cover[(v.size()*3-1)/4]+2));
   insert(ceil(level.back()*.55));insert(ceil(1.7*max(0.,lead)+12));
   insert(ceil(.35*o.c));insert(ceil(.85*o.c));
   insert(ceil(max(0.,lead)+max(10.,.15*peak)));
   insert(ceil(level[v.size()/2]+max(8.,.08*peak)));
 }
 Feat features(int b)const{
   Feat x{};int j=0;
   auto put=[&](double z){x.at(j++)=float(z);};
   auto logx=[](double d){return copysign(log1p(abs(d))*.16,d);};
   int n=101-o.t;
   put(n);put(o.seat);put(v.size());put(ahead);put(ones);put(hot);
   put(logx(peak));put(logx(rms));put(logx(unc));put(logx(lead));
   put(logx(o.v.longbet));put(o.v.age);put(logx(o.c-1000));put(logx(b));put(b/double(max(1,o.c)));
   put(b*2<=o.c);put(logx(b-lead));put(logx(b-peak));put(logx(b+lead));
   put(logx(o.b[0]));put(logx(o.b[2]));
   // Six settlement changes for each of five public forecasts.
   // scenario 0 and 1 use smoothed CDFs, the rest approximate signed common-dealer outcomes.
   for(int h=0;h<5;h++){
     double a[6]{};
     for(auto &z:v){
       double scale=z.sd,stake=h==2?z.last:h==3?z.race:max(1.,1.65*z.last);
       if(h==0)scale=sqrt(z.sd*z.sd+n*pow(.72*z.last+.28*z.power,2));
       auto value=[&](double y,int sign){
         if(h<=1)return .5+.5*tanh(.86*(y+.5-z.gap)/scale);
         double h1=.5+.5*tanh(.86*(y+.5-z.gap-stake)/scale);
         double h2=.5+.5*tanh(.86*(y+.5-z.gap+stake)/scale);
         return (.50+.16*sign)*h1+(.50-.16*sign)*h2;
       };
       double u=value(0,0);
       a[0]+=value(b,1)-u;a[1]+=value(-b,-1)-u;
       a[2]+=value(2*b,1)-u;a[3]+=value(-2*b,-1)-u;
       a[4]+=value(-(b/2),0)-u;
     }
     a[5]=.49*a[0]+.51*a[1];
     for(double y:a)put(y);
   }
   assert(j==F);return x;
 }
};
struct TreeBank{
 struct Node{int index,left,right;double threshold,value;};
 vector<vector<Node>> trees;
 double bias=0;
 void load(string s){
   ifstream f("round3/models/"+s+".tree");int n;f>>bias>>n;
   if(!f||n<=0||n>500)throw runtime_error(s);
   trees.resize(n);
   for(auto &tr:trees){
     int size;f>>size;tr.resize(size);
     for(auto &u:tr)f>>u.index>>u.left>>u.right>>u.threshold>>u.value;
   }
   assert(f);
 }
 double value(const Feat &x)const{
   double z=bias;
   for(const auto &tr:trees){
     int i=0;
     while(tr[i].index>=0){auto &u=tr[i];i=x[u.index]<=u.threshold?u.left:u.right;}
     z+=tr[i].value;
   }
   return z;
 }
 int select(const Snapshot &o,double margin=0)const{
    Targets row(o);
    int best=1;double score=0,ref=0;
    for(int b:row.bids)if(b!=1){
       double s=value(row.features(b));
       if(b==o.b[o.inc])ref=s;
       if(s>score){score=s;best=b;}
    }
    return score>=ref+margin?best:o.b[o.inc];
 }
};
