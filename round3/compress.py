from net import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
data,hold=datasets()
d=np.concatenate((data[:,:7],hold[:,:7]))
x=d[:,:,:D].reshape(-1,D).copy()
p=d[:,:,D+1+A:-1].reshape(-1,A)
del data,hold
z=np.zeros((len(x),A),np.float32)
model=Net(np.random.default_rng(0))
for seed in (17,29,43):
    model.read('mc'+str(seed))
    for i in range(0,len(x),4096):z[i:i+4096]+=model.forward(x[i:i+4096])/3
m=canonical(p)
y=maskmax(z,m)
print('teacher counts',np.bincount(y))
# Group states by observable features. Student approximates the masked teacher's decision.
for j,leaves in enumerate((80,480)):
    k=74995*7
    dec=DecisionTreeClassifier(max_leaf_nodes=leaves,min_samples_leaf=70,random_state=380)
    dec.fit(x[:k],y[:k])
    print('student',leaves,accuracy_score(y[k:],dec.predict(x[k:])),flush=True)
    t=dec.tree_
    with (ROOT/f'models/cl{j}.student').open('w') as f:
        print(t.node_count,file=f)
        for i in range(t.node_count):
            s=np.zeros(A)
            s[dec.classes_]=t.value[i,0]
            print(int(t.feature[i]),t.children_left[i],t.children_right[i],float(t.threshold[i]),*map(float,s),file=f)
