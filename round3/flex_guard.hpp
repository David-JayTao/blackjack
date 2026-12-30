// Uses public previous stakes only, no IDs, targets or hidden cash.
struct FlexGuard {
 bool jump[6]{};
 bool activate(const Snapshot& o){
   if(o.t>=100)return false;
   int n=0,fixed=0;
   for(int i=0;i<6;i++)if(i!=o.seat&&o.prev[i]){
     const auto&e=o.v.e[i];
     if(o.t>70&&e.last>=80&&e.power<=.2*e.last*e.last+3.2000001)jump[i]=true;
     n+=jump[i];
     fixed+=e.last>=5&&abs(e.last-sqrt(e.power))<.02;
   }
   return n>=3||fixed>=2;
 }
 int choose(const Snapshot&o,const PlayerSpec& lite){
   return activate(o)?o.b[o.inc]:lite.choose(o);
 }
};
