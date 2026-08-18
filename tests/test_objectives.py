import numpy as np,pytest
from bayesopt.objectives import HARTMANN6_OPTIMUM,HARTMANN6_OPTIMUM_X,NoisyObjective,hartmann6
def test_known_hartmann_optimum(): assert hartmann6(HARTMANN6_OPTIMUM_X)==pytest.approx(HARTMANN6_OPTIMUM,rel=2e-5)
def test_hartmann_batch_shape(): assert hartmann6(np.full((4,6),.5)).shape==(4,)
def test_hartmann_rejects_out_of_bounds():
    with pytest.raises(ValueError): hartmann6(np.array([1.1,0,0,0,0,0]))
def test_noise_reproducibility():
    x=np.full((5,6),.5); a=NoisyObjective(hartmann6,.05,9); b=NoisyObjective(hartmann6,.05,9); assert np.allclose(a.observe(x),b.observe(x))
