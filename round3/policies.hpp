#include "engine.hpp"
#include "targets.hpp"
struct Net {
 vector<vector<float>> w,bias;
 vector<int> widths;
 explicit Net(const string& name){
   ifstream f("round3/models/"+name+".net",ios::binary);
   int d,n;f.read((char*)&d,4);f.read((char*)&n,4);
   if(!f||d!=D||n<1||n>6)throw runtime_error("network "+name);
   widths.resize(n);f.read((char*)widths.data(),4*n);
   for(int u:widths){
     assert(0<u&&u<=256);
     w.emplace_back(u*d);bias.emplace_back(u);
     f.read((char*)w.back().data(),4*u*d);f.read((char*)bias.back().data(),4*u);
     d=u;
   }
   assert(f&&widths.back()==A);
 }
 void forward(const X &x,float *z)const{
   float tmp[2][256];const float *a=x.data();int n=D;
   for(int i=0;i<int(widths.size());i++){
     int out=widths[i];float *q=tmp[i%2];auto p=w[i].data();
     copy(bias[i].begin(),bias[i].end(),q);
     for(int h=0;h<n;h++){
       float f=a[h];for(int j=0;j<out;j++)q[j]+=p[j]*f;p+=out;
     }
     if(i+1<int(widths.size())) for(int j=0;j<out;j++)q[j]=max(q[j],0.f);
     a=q;n=out;
   }
   for(int j=0;j<A;j++)z[j]+=a[j];
 }
};
struct PlayerSpec {
 string name;
 TreeBank target;
 struct Branch{int id,l,r;double threshold,score[A];};
 vector<Branch> student;
 int limit=101;bool protect=false;
 void loadStudent(string code){
    ifstream f("round3/models/"+code+".student");
    int n;f>>n;assert(f&&n>0);student.resize(n);
    for(auto &node:student){
      f>>node.id>>node.l>>node.r>>node.threshold;
      for(auto &z:node.score)f>>z;
    }
    assert(f);
 }
 int studentaction(const Snapshot& o)const{
   auto x=o.features();int i=0;while(student[i].id>=0){
     auto &u=student[i];i=x[u.id]<=u.threshold?u.l:u.r;
   }
   auto &s=student[i].score;int best=0;
   for(int k=1;k<A;k++)if(find(o.b.begin(),o.b.begin()+k,o.b[k])==o.b.begin()+k&&s[k]>s[best])best=k;
   return best;
 }
 int choose(const Snapshot& o)const{
    int b=choose_raw(o);
    if(protect&&o.t==100&&2*b==o.c&&b>1)b--;
    return b;
 }
 int choose_raw(const Snapshot& o)const{
    if(o.t>=limit)return target.select(o,margin);
    if(!student.empty()){
       if(name=="steady"||name=="calm"){
         int fixed=0,stopped=0;
         for(int i=0;i<6;i++)if(i!=o.seat&&o.prev[i]){
           auto &z=o.v.e[i];
           fixed+=z.last>=5&&abs(z.last-sqrt(z.power))<.15;
           stopped+=z.last==1&&z.m>1090;
         }
         if(fixed>=2||(name=="calm"&&stopped>=2))return o.b[o.inc];
       }
       if(name=="smart"||name=="blend"){
          double peak=0;int big=0,uniform=0;
          for(int i=0;i<6;i++)if(i!=o.seat&&o.prev[i]){
             auto &z=o.v.e[i];peak=max(peak,sqrt(z.power));big+=z.last>=5;uniform+=z.last>=50&&abs(z.last-sqrt(z.power))<1;
          }
          if(uniform>=2 || (name=="blend"&&o.v.age>=5&&o.v.longbet<1.1))return o.b[o.inc];
       }
       if(name=="gate"&&o.v.longbet>=15&&o.t<99)return o.b[o.inc];
       return o.b[studentaction(o)];
    }
    if(name=="signal2"){
      double shortmean=accumulate(std::begin(o.v.recent),std::end(o.v.recent),0.)/5.;
      return shortmean>1.5*o.v.longbet?1:o.b[o.inc];
    }
    if(name=="combo"||name=="comboP")return o.b[action(o)];
    if(!target.trees.empty())return o.b[o.inc];
    return o.b[action(o)];
 }
 map<int,int> tab;
 vector<Net> nets;
 int after=93,lower=1,end=1,wat=5;
 float margin=0;
 PlayerSpec(string s):name(s){
   auto p=s.find('_');
   if(p!=string::npos){
     name=s.substr(0,p);
     string rest=s.substr(p+1);
     if(rest=="safe")lower=2;
     else if(rest=="dense")end=2;
     else if(rest=="plain")end=0;
     else if(rest=="noinfo")lower=0;
     else if(rest[0]=='w')wat=stoi(rest.substr(1));
     else if(rest[0]=='m')margin=stof(rest.substr(1))/100.f;
     else after=stoi(rest);
   }
   if(name=="wt"||name=="end"||name=="signal2"||name=="combo"||name=="student"||name=="gate"){
     target.load(name=="end"?"endbet":"wide");limit=(after==93&&s.find('_')==string::npos)?100:after;
     if(name=="combo"){for(int j:{17,29,43})nets.emplace_back("mc"+to_string(j));after=93;}
     if(name=="student"||name=="gate")loadStudent("mc");
   }
   if(name=="smc"||name=="spp"||name=="sdd")loadStudent(name.substr(1));
   if(name=="steady"||name=="calm"||name=="lite"||name=="big"||name=="smart"||name=="blend"||name=="shield"||name=="comboP"){
     protect=true;
     target.load("endbet");limit=100;
     if(name=="comboP") {for(int j:{17,29,43})nets.emplace_back("mc"+to_string(j));after=93;}
     else if(name!="shield")loadStudent((name=="lite"||name=="steady"||name=="calm")?"cl0":"cl1");
   }
   if(name=="tabq"||name=="tabmc"){
      ifstream f("round3/models/"+name+".tab");int k,a;while(f>>k>>a)tab[k]=a;
      assert(!tab.empty());
   }
   if(name.substr(0,2)=="mc"||name.substr(0,2)=="dd"||name.substr(0,2)=="pp"){
     if(name.size()==2)for(int j:{17,29,43})nets.emplace_back(name+to_string(j));
     else nets.emplace_back(name);
   }
 }
 int action(const Snapshot &o)const{
   if(o.t<after||name=="U")return o.inc;
   if(!nets.empty()){
      float z[A]={};X x=o.features();
      for(auto &nn:nets)nn.forward(x,z);
      int best=0;
      for(int k=1;k<A;k++)if(find(o.b.begin(),o.b.begin()+k,o.b[k])==o.b.begin()+k&&z[k]>z[best])best=k;
      int ref=find(o.b.begin(),o.b.end(),o.b[o.inc])-o.b.begin();
      if(z[best]<z[ref]+margin*nets.size())return ref;
      return best;
   }
   if(!tab.empty()){
     int key=o.v.key(o.seat,o.c,o.t,o.prev);
     return tab.count(key)?tab.at(key):o.inc;
   }
   if(name=="M4")return 0;
   if(name=="Stop")return o.t<100?1:0;
   if(name=="Sym")return 5;
   if(name=="Lead")return 4;
   if(name=="High")return 2;
   if(name=="Wait")return o.t==100?5:1;
   if(name=="Signal"){
      if(o.t==100)return 5;
      double shortmean=accumulate(begin(o.v.recent),std::end(o.v.recent),0.)/5.;
      return shortmean>1.5*o.v.longbet?1:0;
   }
   throw runtime_error("unknown policy "+name);
 }
};
void finish(World &w,const PlayerSpec &player){
   int me=w.who();w.g.watchAt[me]=player.wat;
   while(w.g.t<=100){
     w.gateset();
     auto o=w.obs();
     w.playbet(player.choose(o),player.lower,player.end);
   }
}
