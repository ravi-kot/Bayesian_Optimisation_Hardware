"""Sampling helpers."""
import numpy as np
from scipy.stats import qmc
def sobol_points(n:int,dim:int,seed:int)->np.ndarray:
    if n<=0 or dim<=0: raise ValueError("n and dim must be positive.")
    sampler=qmc.Sobol(d=dim,scramble=True,rng=np.random.default_rng(seed))
    m=int(np.ceil(np.log2(n)))
    return sampler.random_base2(m=m)[:n]
def random_points(n:int,dim:int,seed:int)->np.ndarray:
    if n<=0 or dim<=0: raise ValueError("n and dim must be positive.")
    return np.random.default_rng(seed).uniform(0.,1.,size=(n,dim))
