#include "../round3/policies.hpp"
#include "../round3/flex_guard.hpp"
#include <chrono>
#include <iomanip>

enum Arm {RULE,M4,U,LITE,FLEX,SEED17,SEED29,SEED43,ENS,FLEX_MLP,AGREE,WEIGHTED,ITER,BLEND,
          BANKROLL,LADDER,LOSS_CAP,LOCK_LEAD};
const map<string,Arm> arms={
 {"M4",M4},{"111",U},{"Lite",LITE},{"Flex",FLEX},{"Seed17",SEED17},{"Seed29",SEED29},
 {"Seed43",SEED43},{"Ensemble",ENS},{"FlexMLP",FLEX_MLP},{"Agree",AGREE},{"Weighted",WEIGHTED},
 {"Iter",ITER},{"Blend",BLEND}};
const PlayerSpec *lite;
vector<Net> layers;
vector<Net> iteration;
constexpr array<float,3> weights{.2f,.3f,.5f};

int best(const float *score,const Bids &bets){
    int chosen=0;
    for(int i=1;i<A;i++)if(score[i]>score[chosen]&&
        find(bets.begin(),bets.begin()+i,bets[i])==bets.begin()+i)chosen=i;
    return chosen;
}

using Scores=array<float,A>;
array<Scores,3> teachers(const X &x){
    array<Scores,3> p{};
    for(int i=0;i<3;i++)layers.at(i).forward(x,p[i].data());
    return p;
}
Scores scores(const X &x,Arm a,const array<Scores,3> &p){
    Scores z{};
    if(SEED17<=a&&a<=SEED43)return p[a-SEED17];
    if(a!=ITER)
        for(int i=0;i<3;i++)for(int j=0;j<A;j++)z[j]+=p[i][j]*(a==WEIGHTED?weights[i]:1.f);
    if(a==ITER||a==BLEND)
        for(auto &model:iteration){
            Scores r{};model.forward(x,r.data());
            for(int j=0;j<A;j++)z[j]+=r[j]*(a==BLEND?1.5f:1.f);
        }
    return z;
}

struct Entrant {
    Seat rule{0,93,0,100};
    Arm arm=RULE;
};
const int families=24;
const array<string,families> family_names={"TA","constant","one","proportion","early","late",
 "target","varied_target","M4","111","Lite","Flex","FlexMLP","learned","history","aggression",
 "reserve","reactive","other_cash","other_ladder","mixed","early_mixed","synchronized","unseen_mix"};

Entrant entrant(int family,int index,mt19937 &rng,int split){
    auto r=[&](int n){return int(rng()%n);};
    auto rule=[](int type,int start,int target,int limit){return Entrant{{type,start,target,limit},RULE};};
    auto learned=[](Arm a){return Entrant{{0,93,0,100},a};};
    int t=81+r(19), goal=1050+35*split+r(420);
    switch(family){
      case 0:return rule(2,1,100,100);
      case 1:return rule(1,1,4+r(25+5*split),100);
      case 2:return rule(1,1,1,100);
      case 3:return rule(6,1,10+r(38),100);
      case 4:return rule(3,72+r(15),goal,40+r(61));
      case 5:return rule(3,97+r(4),goal,40+r(61));
      case 6:return rule(3,93,1150,100);
      case 7:return rule(3,t,goal,28+r(73));
      case 8:return learned(M4);
      case 9:return learned(U);
      case 10:return learned(LITE);
      case 11:return learned(FLEX);
      case 12:return learned(FLEX_MLP);
      case 13:return learned(array<Arm,5>{U,LITE,FLEX,ENS,FLEX_MLP}[r(5)]);
      case 14:return learned(array<Arm,6>{M4,U,LITE,FLEX,FLEX_MLP,AGREE}[r(6)]);
      case 15:return rule(index%2?6:3,79+r(16),index%2?3+r(6):1530+r(470),82+r(19));
      case 16:return rule(index%2?1:3,95+r(6),index%2?2+r(5):1055+r(140),8+r(9));
      case 17:return rule(4+r(2),t,0,100);
      case 18:
        if(split==3)return {{2,70+r(15),12+r(13),100},LOSS_CAP};
        return {{2,67+r(28),4+r(6),100},BANKROLL};
      case 19:
        if(split==3)return {{2,82+r(15),1130+r(100),100},LOCK_LEAD};
        return {{2,87+r(10),1180+44*split+r(130),100},LADDER};
      case 20:return entrant(array<int,7>{0,3,5,7,12,17,18}[r(7)],index,rng,split);
      case 21:return entrant(array<int,6>{3,4,8,11,17,18}[r(6)],index,rng,split);
      case 22:return rule(3,split==3?94:93,split==3?1208:1150,100);
      default:return entrant(array<int,7>{7,10,12,15,16,18,19}[r(7)],index,rng,split);
    }
}

struct Match {
    Game game;
    array<Entrant,6> seats{};
    array<int,6> mode{};
    array<FlexGuard,6> guard{};
    array<int,6> losing{}, high{1000,1000,1000,1000,1000,1000};
    explicit Match(int seed):game(seed,8,3){}
    void assign(const array<Entrant,6> &p){
        seats=p;
        for(int i=0;i<6;i++)game.seats[i]=seats[i].rule;
    }
    int rank()const{return game.rank(game.hero);}
    Snapshot view(int i)const{return Snapshot(i,game.cash[i],game.t,mode[i],game.prev,game.view[i]);}
    int neural_bet(int i,Arm a,const Snapshot &o){
        if(a==FLEX)return guard[i].choose(o,*lite);
        if(a==LITE||o.t==100)return lite->choose(o);
        if(a>=FLEX_MLP && guard[i].activate(o))return o.b[o.inc];
        if(o.f.k==0||o.c<=2*(101-o.t))return 1;
        auto x=o.features();
        auto p=teachers(x);
        auto z=scores(x,a,p);
        int chosen=best(z.data(),o.b);
        if(a==AGREE){
            int a0=best(p[0].data(),o.b),a1=best(p[1].data(),o.b),a2=best(p[2].data(),o.b);
            int tree=lite->studentaction(o);
            if((a0!=a1||a1!=a2)&&z[chosen]-z[tree]<.36)chosen=tree;
        }
        return o.b[chosen];
    }
    int proposal(int i){
        Arm a=seats[i].arm;
        if(a==RULE)return 0;
        const auto &s=seats[i].rule;int c=game.cash[i],t=game.t;
        if(a==BANKROLL)return t<s.start?1:min(c,max(1,c/s.target));
        if(a==LADDER)return t<s.start?1:max(1,min({c/3,c-1,s.target-c}));
        if(a==LOSS_CAP)return t<s.start?1:max(1,min(c/4,s.target*(1<<losing[i])));
        if(a==LOCK_LEAD)return t<s.start||c>=s.target?1:max(1,min(c/4,s.target-c+2*(high[i]-c)));
        if(t<93)return 1;
        if(gate(t))mode[i]=lookup(game.view[i].key(i,c,t,game.prev));
        if(a==M4)return game.view[i].bid(i,c,t,game.prev,0);
        if(a==U)return game.view[i].bid(i,c,t,game.prev,mode[i]);
        auto o=view(i);
        return neural_bet(i,a,o);
    }
    void step(int forced=0){
        for(int i=0;i<6;i++)game.forced[i]=game.out[i]?0:proposal(i);
        if(forced)game.forced[game.hero]=forced;
        array<int,6> before;
        copy_n(game.cash,6,before.begin());
        game.step();
        for(int i=0;i<6;i++){
            if(seats[i].arm==LOSS_CAP)
                losing[i]=game.cash[i]<before[i]?min(4,losing[i]+1):0;
            if(seats[i].arm==LOCK_LEAD)high[i]=max(high[i],game.cash[i]);
        }
    }
    void prefix(){
        if(none_of(seats.begin(),seats.end(),[](Entrant p){return p.arm>=BANKROLL;}))
            game.play(93,false);
        else while(game.t<93)step();
    }
    void rest(){while(game.t<=100)step();}
};

Match setup(int seed,int family,int split,Arm arm){
    Match m(seed);mt19937 rng(seed+21303u);array<Entrant,6> seats{};
    for(int i=0;i<6;i++)seats[i]=i==m.game.hero ? Entrant{{0,93,0,100},arm}:entrant(family,i,rng,split);
    m.assign(seats);return m;
}

const array<array<int,8>,8> league_mix={{
 {{3,4,5,7,11,12,17,20}}, {{8,9,9,10,11,12,13,14}}, {{0,1,3,7,11,15,16,20}},
 {{4,5,12,14,16,18,19,21}}, {{10,11,11,12,12,13,14,19}}, {{22,22,22,22,6,7,11,18}},
 {{1,5,7,12,15,17,19,23}}, {{0,2,4,12,16,18,19,23}},
}};

struct LeagueResult {
    int points=0,place=1,sole=1,zero=0,first=0;
    array<int,5> round{};
};
LeagueResult league(int seed,int family,int split,Arm arm){
    mt19937 rng(seed+1120578u);
    Entrant population[30];
    for(int i=1;i<30;i++){
        int k=league_mix.at(family)[rng()%8];
        population[i]=entrant(k,i,rng,split);
    }
    population[0]={{0,93,0,100},arm};
    int ids[30],sum[30]{};iota(ids,ids+30,0);shuffle(ids,ids+30,rng);
    LeagueResult result;
    for(int round=0;round<5;round++){
        stable_sort(ids,ids+30,[&](int a,int b){return sum[a]<sum[b];});
        int before=sum[0];
        for(int tab=0;tab<5;tab++)for(int j=0;j<20;j++){
            Match m(static_cast<int>(rng()));
            array<int,6> order{};
            copy_n(ids+tab*6,6,order.begin());shuffle(order.begin(),order.end(),rng);
            array<Entrant,6> p{};
            for(int i=0;i<6;i++)p[i]=population[order[i]];
            m.assign(p);m.prefix();m.rest();
            for(int i=0;i<6;i++){
                auto rank=m.game.rank(i);
                sum[order[i]]+=rank;
                if(order[i]==0){result.zero+=(m.game.cash[i]<=0);result.first+=(rank==1);}
            }
        }
        result.round[round]=sum[0]-before;
    }
    result.points=sum[0];for(int i=1;i<30;i++){
        result.place+=sum[i]<sum[0];
        result.sole &= sum[i]>sum[0];
    }
    return result;
}

void sample(int seed,int j,int family,int futures,ostream &out){
    auto m=setup(seed,family,1,FLEX_MLP);m.prefix();mt19937 rng(seed+34512u);
    vector<float> data;
    for(int t=93;t<100;t++){
        int i=m.game.hero;
        int base=m.proposal(i);
        auto o=m.view(i);
        auto x=o.features();
        array<float,A> sums{},ss{};
        for(int rep=0;rep<futures;rep++){
            mt19937 shared(rng());
            int ranks[A]{};
            for(int a=0;a<A;a++){
                auto prior=find(o.b.begin(),o.b.begin()+a,o.b[a]);
                if(prior!=o.b.begin()+a){ranks[a]=ranks[prior-o.b.begin()];continue;}
                Match branch=m;branch.game.shoe.g=shared;
                branch.step(o.b[a]);branch.rest();ranks[a]=branch.rank();
            }
            float center=accumulate(ranks,ranks+A,0.f)/A;
            for(int a=0;a<A;a++){
                auto value=center-ranks[a];sums[a]+=value;ss[a]+=value*value;
            }
        }
        data.push_back(j);data.push_back(family);data.push_back(t);
        data.insert(data.end(),x.begin(),x.end());
        data.insert(data.end(),o.b.begin(),o.b.end());
        for(float z:sums)data.push_back(z/futures);
        for(float z:ss)data.push_back(z/futures);
        m.step(j%4==0?o.b[rng()%A]:base);
    }
    out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(float));
}

void trace(int seed,int first,int count,Arm arm,bool with_cards){
    tracing=with_cards;
    for(int j=first;j<first+count;j++){
        int s=seed+j;auto m=setup(s,j%families,3,arm);
        cout<<s<<','<<m.game.hero<<',';
        for(auto p:m.seats)cout<<p.rule.type<<' '<<p.rule.start<<' '<<p.rule.target<<' '
            <<p.rule.limit<<' '<<int(p.arm)<<' ';
        if(with_cards){
            cout<<','<<flush;m.prefix();m.rest();cout<<',';
            for(int i=0;i<6;i++)cout<<m.game.rank(i)<<' ';
        }
        cout<<'\n';
    }
}

void states(int seed,int first,int count){
    cout<<setprecision(10);
    for(int j=first;j<first+count;j++){
        int s=seed+j;auto m=setup(s,j%families,2,FLEX_MLP);
        try{
            m.prefix();ostringstream line;line<<setprecision(10);
            while(m.game.t<100){
                int i=m.game.hero, amount=m.proposal(i);
                auto o=m.view(i);
                auto x=o.features();
                auto p=teachers(x);
                auto z=scores(x,FLEX_MLP,p);
                line<<s<<','<<o.t;
                for(auto v:x)line<<','<<v;
                for(auto b:o.b)line<<','<<b;
                for(auto v:p)for(auto q:v)line<<','<<q;
                for(auto q:z)line<<','<<q;
                line<<','<<o.b[best(z.data(),o.b)]<<','<<amount<<'\n';
                m.step();
            }
            cout<<line.str();
        }catch(int){cerr<<"shoe_empty,"<<s<<'\n';}
    }
}

int main(int argc,char **argv){
    if(argc<5)return 2;
    initall();PlayerSpec p("lite");lite=&p;
    for(string key:{"mc17","mc29","mc43"})layers.emplace_back(key);
    string task=argv[1];
    int base=stoi(argv[2]),first=stoi(argv[3]),count=stoi(argv[4]);
    if(task=="states"){states(base,first,count);return 0;}
    for(int i=5;i<argc;i++)if(string(argv[i])=="Iter"||string(argv[i])=="Blend"){
        iteration.emplace_back("../../round5/models/iter17");
        iteration.emplace_back("../../round5/models/iter43");
        break;
    }
    if(task=="trace"||task=="roster"){trace(base,first,count,arms.at(argv[5]),task=="trace");return 0;}
    for(int j=first;j<first+count;j++){
        int seed=base+j, family=j%(task=="league"?int(league_mix.size()):families);
        try{
            if(task=="train"){sample(seed,j,family,stoi(argv[5]),cout);continue;}
            ostringstream line;
            if(task=="league"){
                for(int i=5;i<argc;i++){
                    auto r=league(seed,family,base>=1320000000?3:2,arms.at(argv[i]));
                    line<<seed<<','<<family<<','<<argv[i]<<','<<r.points/100.<<','<<r.place<<','
                        <<r.sole<<','<<r.first<<','<<r.zero;
                    for(int v:r.round)line<<','<<v;
                    line<<'\n';
                }
            }else if(task=="desk"){
                auto pre=setup(seed,family,base>=1320000000?3:2,FLEX);pre.prefix();
                for(int i=5;i<argc;i++){
                    auto m=pre;m.seats[m.game.hero].arm=arms.at(argv[i]);m.rest();
                    line<<seed<<','<<family<<','<<argv[i]<<','<<m.rank()<<','<<m.game.cash[m.game.hero]<<'\n';
                }
            }else return 2;
            cout<<line.str();
        }catch(int){cerr<<"shoe_empty,"<<seed<<'\n';}
    }
}

