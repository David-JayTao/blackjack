#include "../round3/policies.hpp"
#include "../round3/flex_guard.hpp"
#include <iomanip>

constexpr int choices = 9, features = 69;
using Inputs = array<float, features>;
using Wagers = array<int, choices>;

struct Decision {
    Inputs x{};
    Wagers bids{};
    Decision(const Snapshot &o, FlexGuard &guard, const PlayerSpec &lite) {
        bool fallback = guard.activate(o);
        bids[0] = fallback ? o.b[o.inc] : lite.choose(o);
        bids[1] = o.b[o.inc];
        copy(o.b.begin(), o.b.end(), bids.begin()+2);
        auto x0 = o.features();
        copy(x0.begin(), x0.end(), x.begin());
        x[56] = fallback;
        double low = 1e9, high = -1e9;
        int jumps = 0, active = 0, stopped = 0;
        for (int i=0; i<6; ++i) if (i!=o.seat && o.prev[i]) {
            const auto &e = o.v.e[i];
            jumps += guard.jump[i];
            stopped += guard.jump[i] && e.last == 1;
            if (e.last >= 5) {
                // 区间宽度只是公开下注与余额估计的一致性信号。
                double implied = e.m + e.last;
                low = min(low, implied);
                high = max(high, implied);
                ++active;
            }
        }
        x[57] = jumps/5.;
        x[58] = stopped/5.;
        x[59] = active>=2 ? log1p(high-low)*.16 : 0;
        for (int i=0; i<choices; ++i) x[60+i] = log1p(bids[i]-1)*.16;
    }
};

struct Predictor {
    struct Node {int feature, left, right; double threshold; array<double, choices> value;};
    vector<Node> nodes;
    vector<vector<float>> matrix, bias;
    bool sets = false, signal = true;
    Predictor() = default;
    explicit Predictor(const string &name) {
        if (name=="Flex" || name=="lite" || name=="U") return;
        signal = name.rfind("nosignal_",0)!=0;
        ifstream in("round4/models/"+name+".txt");
        string kind;
        in >> kind;
        if (kind=="tree") {
            int n; in>>n; nodes.resize(n);
            for (auto &v:nodes) {
                in>>v.feature>>v.left>>v.right>>v.threshold;
                for (auto &s:v.value) in>>s;
            }
        } else if (kind=="sets" || kind=="flat") {
            sets=kind=="sets";
            int n; in>>n; matrix.resize(n); bias.resize(n);
            for (int l=0;l<n;++l) {
                int i,o;in>>i>>o; matrix[l].resize(i*o); bias[l].resize(o);
                for (auto &v:matrix[l])in>>v;
                for (auto &v:bias[l])in>>v;
            }
        }
        if (!in || (nodes.empty() && matrix.empty())) throw runtime_error("missing predictor "+name);
    }
    Wagers::value_type bet(Decision d, double threshold) const {
        if(!signal) fill(d.x.begin()+56,d.x.begin()+60,0);
        array<double, choices> scores{};
        if (!nodes.empty()) {
            int i=0;
            while (nodes[i].feature>=0) {
                auto &v=nodes[i];
                i=d.x[v.feature]<=v.threshold?v.left:v.right;
            }
            scores=nodes[i].value;
        } else {
            auto layer=[&](int l,const float *x, float *y, bool relu){
                const int o=bias[l].size(), n=matrix[l].size()/o;
                for(int j=0;j<o;j++){
                    float z=bias[l][j];
                    for(int k=0;k<n;k++) z+=matrix[l][j*n+k]*x[k];
                    y[j]=relu?max(0.f,z):z;
                }
            };
            float input[128]{}, temp[128]{}, output[128]{};
            int l=0;
            if(sets){
                copy_n(d.x.begin(),31,input);copy(d.x.begin()+56,d.x.end(),input+31);
                for(int j=0;j<5;j++)if(d.x[31+5*j+2]>0){
                    float rep[12];layer(0,d.x.data()+31+5*j,rep,true);
                    for(int k=0;k<12;k++){input[44+k]+=rep[k]/5;input[56+k]=max(rep[k],input[56+k]);}
                }
                l=1;
            }else copy(d.x.begin(),d.x.end(),input);
            layer(l,input,temp,true);layer(l+1,temp,output,true);layer(l+2,output,temp,false);
            copy_n(temp,choices,scores.begin());
        }
        double best=scores[0]+threshold;
        int bid=d.bids[0];
        for(int i=1;i<choices;i++)
            if(find(d.bids.begin(),d.bids.begin()+i,d.bids[i])==d.bids.begin()+i&&scores[i]>best){
                bid=d.bids[i];best=scores[i];
            }
        return bid;
    }
};

const string rivals[]={"U","lite","Flex","selfbet","leadbet"};
struct Match {
    World w;
    array<string,6> names;
    FlexGuard guards[6];
    Match(int seed, int kind):w(seed,kind%22,3){}
    void setup(int seed,int kind,int split){
        mt19937 rng(seed+121);
        int start=split==1 ? 81 : split==2 ? 85 : 89;
        for(int i=0;i<6;i++) if(i!=w.who()){
            int z=rng()%100, t=start+rng()%(101-start);
            auto &s=w.g.seats[i];
            w.role[i]=0;
            if(kind==0 || (kind==4&&i%2==0)){
                s={3,93,split==1?1060+int(rng()%160):split==2?1150:1240,100};
            }else if(kind==1 || (kind==5&&i%2==0)){
                s={3,t,1030+split*60+int(rng()%330),30+int(rng()%71)};
            }else if(kind==2 || (kind>=4&&z<60)){
                s={0,93};names[i]=rivals[rng()%5];
            }else if(kind==3 || z<72){
                if(z<24)s={2};
                else if(z<49)s={1,1,1+int(rng()%(3+split*6))};
                else if(z<68)s={6,1,10+int(rng()%60)};
                else s={0,t};
            }else s={4+int(rng()%2),t};
        }
    }
    Snapshot obs(int i) const {
        return Snapshot(i,w.g.cash[i],w.g.t,w.mode[i],w.g.prev,w.g.view[i]);
    }
    void gates(){
        auto &g=w.g;
        if(gate(g.t))for(int i=0;i<6;i++)if(!g.out[i]&&(i==w.who()||!names[i].empty()))
            w.mode[i]=lookup(g.view[i].key(i,g.cash[i],g.t,g.prev));
    }
    int rival(int i,const PlayerSpec &lite){
        auto o=obs(i);
        auto &name=names[i];
        if(name=="U") return o.b[o.inc];
        if(name=="Flex")return guards[i].choose(o,lite);
        if(name=="lite")return lite.choose(o);
        // 独立经济规则以自身余额分配风险，或按领先差逐步追赶。
        if(name=="selfbet")return o.t<96?1:max(1,min(o.c-2*(101-o.t),o.c/3));
        double lead=o.c;
        for(int j=0;j<o.f.k;j++)lead=max(lead,o.f.m[j]);
        return max(1,min({o.c-2*(101-o.t),o.c/5,int(ceil(lead-o.c))+1}));
    }
    void step(int bid,const PlayerSpec &lite){
        auto &g=w.g;
        g.forced[w.who()]=bid;
        for(int i=0;i<6;i++)if(i!=w.who()&&!g.out[i]&&!names[i].empty())
            g.forced[i]=rival(i,lite);
        g.step();
    }
    void rest(const PlayerSpec &lite,bool use_flex){
        while(w.g.t<=100){
            gates();auto o=obs(w.who());
            step(use_flex?guards[w.who()].choose(o,lite):o.b[o.inc],lite);
        }
    }
    int select(const string &name,const Predictor &predict,const PlayerSpec &lite){
        int i=w.who();
        gates();
        auto o=obs(i);
        if(name=="Flex") return guards[i].choose(o,lite);
        if(name=="lite"||o.t==100&&name!="U") return lite.choose(o);
        if(name=="U") return o.b[o.inc];
        return predict.bet(Decision(o,guards[i],lite),.06);
    }
    void evaluate(const string &name,const Predictor &predict,const PlayerSpec &lite){
        while(w.g.t<=100)step(select(name,predict,lite),lite);
    }
};

void collect(int start,int count,int futures,bool continuation,int seed_base, const PlayerSpec &lite){
    for(int j=start;j<start+count;j++){
        int seed=seed_base+j, kind=j%6;
        try{
            Match m(seed,kind);m.setup(seed,kind,seed_base==900000000?1:2);
            m.w.prefix();vector<float> rows;
            mt19937 r(seed+666);
            while(m.w.g.t<100){
                m.gates();auto o=m.obs(m.w.who());
                Decision d(o,m.guards[m.w.who()],lite);
                array<float,choices> values{}, squares{};
                for(int rep=0;rep<futures;rep++){
                    mt19937 cards(r());int ref=0;
                    array<int,choices> ranks{};
                    for(int a=0;a<choices;a++){
                        auto p=find(d.bids.begin(),d.bids.begin()+a,d.bids[a]);
                        if(p!=d.bids.begin()+a)ranks[a]=ranks[p-d.bids.begin()];
                        else{
                            Match branch=m;branch.w.g.shoe.g=cards;
                            branch.step(d.bids[a],lite);branch.rest(lite,continuation);
                            ranks[a]=branch.w.rank();
                        }
                        if(!a)ref=ranks[a];
                        float y=ref-ranks[a];values[a]+=y;squares[a]+=y*y;
                    }
                }
                rows.push_back(j);rows.push_back(kind);
                rows.insert(rows.end(),d.x.begin(),d.x.end());
                for(float a:values)rows.push_back(a/futures);
                for(float a:squares)rows.push_back(a/futures);
                int a=j%4<2?0:j%4==2?1:r()%choices;
                m.step(d.bids[a],lite);
            }
            cout.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(float));
        }catch(int){cerr<<"shoe_empty,"<<seed<<'\n';}
    }
}

void league(int seed,int kind,int split,const string &name,const Predictor &p,
            const PlayerSpec &lite,ostream &out){
    mt19937 rng(seed+412522);
    Seat seats[30]{};
    string names[30];
    for(int i=1;i<30;i++){
        Match roster(seed+i,kind);
        roster.setup(seed+i,kind,split);
        int j=(roster.w.who()+1+i%5)%6;
        seats[i]=roster.w.g.seats[j];
        names[i]=roster.names[j];
    }
    int scores[30]{},ids[30];
    iota(ids,ids+30,0);
    shuffle(ids,ids+30,rng);
    int zero=0, ranks[7]{};
    for(int round=0;round<5;round++){
        stable_sort(ids,ids+30,[&](int a,int b){return scores[a]<scores[b];});
        for(int group=0;group<5;group++)for(int game=0;game<20;game++){
            Match m(rng(),kind);
            int ids_local[6];
            copy_n(ids+group*6,6,ids_local);
            shuffle(ids_local,ids_local+6,rng);
            bool has_hero=false;
            for(int i=0;i<6;i++){
                int id=ids_local[i];
                m.w.g.seats[i]=seats[id];
                m.names[i]=names[id];
                if(!id){m.w.g.hero=i;has_hero=true;}
            }
            m.w.prefix();
            if(has_hero){
                m.evaluate(name,p,lite);
                zero+=m.w.g.cash[m.w.who()]<=0;
                ranks[m.w.rank()]++;
            }else{
                // Match::step forces the designated seat. Use its own policy.
                while(m.w.g.t<=100){
                    m.gates();
                    int i=m.w.who();
                    int bid=m.names[i].empty()
                        ? m.w.g.seats[i].bet(i,m.w.g.cash[i],m.w.g.t,
                            m.w.g.view[i],m.w.g.prev,0)
                        : m.rival(i,lite);
                    m.step(bid,lite);
                }
            }
            for(int i=0;i<6;i++)scores[ids_local[i]]+=m.w.g.rank(i);
        }
    }
    int place=1;bool sole=true;
    for(int i=1;i<30;i++){
        place+=scores[i]<scores[0];
        sole&=scores[i]>scores[0];
    }
    out<<seed<<','<<kind<<','<<name<<','<<scores[0]/100.<<','<<place<<','<<sole<<','<<zero;
    for(int i=1;i<=6;i++)out<<','<<ranks[i];
    out<<'\n';
}

int main(int argc,char **argv){
    initall();PlayerSpec lite("lite");
    string task=argv[1];
    int base=stoi(argv[2]),start=stoi(argv[3]),count=stoi(argv[4]);
    if(task=="train"){
        collect(start,count,stoi(argv[5]),stoi(argv[6]),base,lite);
        return 0;
    }
    if(task=="trace" || task=="roster"){
        string name=argv[5];
        Predictor p(name);
        tracing=task=="trace";
        for(int j=start;j<start+count;j++){
            Match m(base+j,j%6);m.setup(base+j,j%6,3);
            cout<<base+j<<','<<m.w.who()<<',';
            for(int i=0;i<6;i++){
                auto s=m.w.g.seats[i];
                cout<<s.type<<' '<<s.start<<' '<<s.target<<' '<<s.limit<<' '
                    <<(m.names[i].empty()?"-":m.names[i])<<' ';
            }
            if(tracing){
                cout<<',';cout.flush();
                m.w.prefix();m.evaluate(name,p,lite);
                cout<<',';
                for(int i=0;i<6;i++)cout<<m.w.g.rank(i)<<' ';
            }
            cout<<'\n';
        }
        return 0;
    }
    if(task=="desk" || task=="league"){
        vector<Predictor> specs;
        for(int i=5;i<argc;i++)specs.emplace_back(argv[i]);
        for(int j=start;j<start+count;j++){
            int seed=base+j,kind=j%6;
            try{
                ostringstream line;
                const int split=base>=1000000000?3:2;
                if(task=="league"){
                    for(int i=5;i<argc;i++)league(seed,kind,split,argv[i],specs[i-5],lite,line);
                }else{
                    Match m(seed,kind);m.setup(seed,kind,split);m.w.prefix();
                    for(int i=5;i<argc;i++){
                        auto b=m;b.evaluate(argv[i],specs[i-5],lite);
                        line<<seed<<','<<kind<<','<<argv[i]<<','<<b.w.rank()<<','<<b.w.g.cash[b.w.who()]<<'\n';
                    }
                }
                cout<<line.str();
            }catch(int){cerr<<"shoe_empty,"<<seed<<'\n';}
        }
    }
    return 0;
}
