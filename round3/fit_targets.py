from net import *
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
import sys

def distill():
    data,_=datasets()
    x=data[:,:,:D].reshape(-1,D).copy()
    for name in ['mc','dd','pp']:
        model=Net(np.random.default_rng(0))
        z=np.zeros((len(x),A),np.float32)
        for seed in [17,29,43]:
            model.read(name+str(seed))
            for i in range(0,len(z),4096):
                z[i:i+4096]+=model.forward(x[i:i+4096])/3
        z-=z.mean(1,keepdims=True)
        dec=DecisionTreeRegressor(max_leaf_nodes=192,min_samples_leaf=160,random_state=811)
        dec.fit(x,z)
        print(name, 'logit approximation MSE',((z-dec.predict(x))**2).mean(),flush=True)
        t=dec.tree_
        with (ROOT/f'models/{name}.student').open('w') as f:
            print(t.node_count,file=f)
            for j in range(t.node_count):print(int(t.feature[j]),t.children_left[j],t.children_right[j],float(t.threshold[j]),*map(float,t.value[j,:,0]),file=f)
def build(name,focus,steps,leaf):
    p=np.concatenate([np.fromfile(ROOT/f'data/target_{i}.raw',np.float32).reshape(-1,56) for i in range(16)])
    test=p[p[:,52]>=150000]
    train=p[(p[:,52]<150000)&(p[:,0]<=focus)]
    del p
    print(name,len(train),'unique prefixes',len(np.unique(train[:,52])),len(test),flush=True)
    model=HistGradientBoostingRegressor(max_leaf_nodes=leaf,learning_rate=.08,max_iter=steps,
                 min_samples_leaf=350,l2_regularization=30,early_stopping=False,random_state=811)
    model.fit(train[:,:51],train[:,51])
    print('trained',flush=True)
    with (ROOT/f'models/{name}.tree').open('w') as f:
        print(float(model._baseline_prediction.ravel()[0]),len(model._predictors),file=f)
        for (tree,) in model._predictors:
            print(len(tree.nodes),file=f)
            for row in tree.nodes:
                print(-1 if row['is_leaf'] else row['feature_idx'],row['left'],row['right'],
                      float(row['num_threshold']),float(row['value']),file=f)
    pred=model.predict(test[:,:51])
    np.savez(ROOT/f'data/{name}_check.npz',x=test[:5000,:51],y=pred[:5000])
    # Ex-post one-action replacement before following U, evaluated only on new prefix IDs.
    for time in [1,2,3,4,5,6,7,8]:
        idx=test[:,0]==time
        ids,back=np.unique(test[idx,52],return_inverse=True)
        val=np.zeros(len(ids));ref=np.zeros(len(ids));z=np.zeros(len(ids))
        for j,diff,b,b0,y in zip(back,test[idx,51],test[idx,53],test[idx,54],pred[idx]):
            if y>z[j]:z[j]=y;val[j]=diff
            if b==b0:ref[j]=diff
        print(101-time,len(ids),'mean_gain_over_U',round(np.mean(val-ref),5),'se',round(np.std(val-ref)/len(ids)**.5,5))
if __name__=='__main__':
    if sys.argv[1]=='distill':distill()
    else:build(sys.argv[1],*map(int,sys.argv[2:]))
