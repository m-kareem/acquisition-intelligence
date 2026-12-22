"""Build compact policy curves for the public, entirely fictional example."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def market(seed):
    rng = np.random.default_rng(seed)
    # Independent historical and evaluation owners. Some own two properties.
    n = 40000
    owner = np.repeat(np.arange(n), 1 + rng.binomial(1, .25, n))
    m = len(owner)
    equity = rng.beta(2,2,m)
    tenure = rng.gamma(2,5,m)
    value = rng.lognormal(12 + .15*(seed-9), .5, m)
    age = rng.uniform(0,100,m)
    features = np.c_[equity,np.log(value),np.log1p(tenure),age]
    train = owner < 20000
    scaler = StandardScaler().fit(features[train])
    X = scaler.transform(features)
    clusters = KMeans(6, random_state=42,n_init=10).fit(X[train]).predict(X)
    # Synthetic historical returns per property, including zeros.
    prob = .004 + .026*(equity>.56) + .024*(age>60) + .018*(tenure>10)
    margin = np.clip(value*.004,200,2400)
    history = rng.binomial(1,prob)*margin
    scores = np.bincount(clusters[train],history[train])/np.bincount(clusters[train])
    due = rng.random(n) > .22
    test = np.flatnonzero(~train & due[owner])
    curves = {}
    for name,rank in [('Segments',scores[clusters]),('Equity',equity),('Random',rng.random(m))]:
        # Randomize ties. Highest ranked property represents each eligible owner.
        order = test[np.lexsort((rng.random(len(test)),-rank[test]))]
        first = np.unique(owner[order],return_index=True)[1]
        picks = order[np.sort(first)]
        assert len(set(owner[picks])) == len(picks) >= 10000
        assert due[owner[picks]].all() and not train[picks].any()
        def curve(x):
            return [0]+np.cumsum(x[picks])[:10000][99::100].round(4).tolist()
        curves[name] = [curve(prob),curve(prob*margin),curve(prob*(1-prob)*margin**2)]
    return curves

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        data = {name:market(i) for i,name in enumerate(['Harbor','Grove','Summit'],9)}
    with open('curves.js','w') as f:
        f.write('const curves = '+json.dumps(data)+';')
    for name,v in data.items():
        print(name,[(k,round(a[1][50]-5000*12),round(a[0][50],1)) for k,a in v.items()])
