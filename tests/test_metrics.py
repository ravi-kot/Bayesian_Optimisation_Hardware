import numpy as np
from bayesopt.metrics import evaluations_to_fraction,simple_regret
def test_simple_regret_never_negative():
    r=simple_regret(np.array([1.,2.,4.]),3.); assert np.all(r>=0) and r[-1]==0
def test_evaluations_to_fraction(): assert evaluations_to_fraction(np.array([1.,2.,2.9]),3.,.95)==3 and evaluations_to_fraction(np.array([1.,2.]),3.,.95) is None
