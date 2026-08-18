"""Synthetic objectives used as controlled expensive-process emulators."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
HARTMANN6_OPTIMUM = 3.322368011415515
HARTMANN6_OPTIMUM_X = np.array([0.20169,0.150011,0.476874,0.275332,0.311652,0.6573],dtype=float)
_ALPHA=np.array([1.0,1.2,3.0,3.2])
_A=np.array([[10.,3.,17.,3.5,1.7,8.],[.05,10.,17.,.1,8.,14.],[3.,3.5,1.7,10.,17.,8.],[17.,8.,.05,10.,.1,14.]])
_P=1e-4*np.array([[1312,1696,5569,124,8283,5886],[2329,4135,8307,3736,1004,9991],[2348,1451,3522,2883,3047,6650],[4047,8828,8732,5743,1091,381]],dtype=float)
def hartmann6(x: np.ndarray) -> np.ndarray | float:
    arr=np.asarray(x,dtype=float)
    if arr.shape[-1]!=6: raise ValueError("Hartmann-6 expects exactly six input dimensions.")
    if np.any((arr<0.)|(arr>1.)): raise ValueError("Hartmann-6 inputs must lie inside [0, 1]^6.")
    shape=arr.shape[:-1]; points=arr.reshape(-1,6)
    inner=np.sum(_A[None,:,:]*(points[:,None,:]-_P[None,:,:])**2,axis=2)
    values=np.sum(_ALPHA[None,:]*np.exp(-inner),axis=1).reshape(shape)
    return float(values) if values.ndim==0 else values
@dataclass
class NoisyObjective:
    function: Callable[[np.ndarray], np.ndarray | float]
    noise_std: float=0.05
    seed: int=0
    def __post_init__(self):
        if self.noise_std<0: raise ValueError("noise_std must be non-negative.")
        self._rng=np.random.default_rng(self.seed)
    def true(self,x): return self.function(x)
    def observe(self,x):
        values=np.asarray(self.function(x),dtype=float)
        observed=values+self._rng.normal(0.,self.noise_std,size=values.shape)
        return float(observed) if observed.ndim==0 else observed
