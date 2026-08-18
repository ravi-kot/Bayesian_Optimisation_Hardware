import numpy as np
from bayesopt.acquisition import expected_improvement,upper_confidence_bound
def test_ei_is_nonnegative_and_finite():
    v=expected_improvement(np.array([0.,1.]),np.array([.2,.3]),.5); assert np.all(v>=0) and np.all(np.isfinite(v))
def test_ei_rewards_promising_candidate(): assert expected_improvement(np.array([.2,1.2]),np.array([.1,.1]),.5)[1]>0
def test_ucb_adds_uncertainty_bonus(): assert upper_confidence_bound(np.array([1.,1.]),np.array([.1,.5]),2.)[1]>upper_confidence_bound(np.array([1.,1.]),np.array([.1,.5]),2.)[0]
