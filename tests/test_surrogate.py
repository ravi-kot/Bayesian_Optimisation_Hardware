import numpy as np,pytest
from bayesopt.surrogate import GaussianProcessSurrogate
def test_gp_predict_shapes_and_positive_std():
    r=np.random.default_rng(0); x=r.uniform(size=(10,6)); y=np.sin(x[:,0]); gp=GaussianProcessSurrogate(6,.01).fit(x,y); m,s=gp.predict(r.uniform(size=(7,6))); assert m.shape==(7,) and s.shape==(7,) and np.all(s>0)
def test_gp_requires_fit_before_predict():
    with pytest.raises(RuntimeError): GaussianProcessSurrogate(6,.01).predict(np.zeros((1,6)))
