"""Gaussian-process surrogate model."""
from __future__ import annotations
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
class GaussianProcessSurrogate:
    def __init__(self,dim:int,noise_std:float,seed:int=0):
        if dim<=0: raise ValueError("dim must be positive.")
        self.dim=dim; self.noise_std=noise_std
        kernel=ConstantKernel(1.0,(1e-2,1e2))*Matern(length_scale=np.full(dim,.3),length_scale_bounds=(5e-2,2.),nu=2.5)
        self.model=GaussianProcessRegressor(kernel=kernel,alpha=max(noise_std**2,1e-10),normalize_y=True,n_restarts_optimizer=0,random_state=seed)
        self._is_fit=False
    def fit(self,x,y):
        x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
        if x.ndim!=2 or x.shape[1]!=self.dim: raise ValueError(f"x must have shape (n, {self.dim}).")
        if len(x)!=len(y): raise ValueError("x and y must contain the same number of observations.")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=ConvergenceWarning); self.model.fit(x,y)
        self._is_fit=True; return self
    def predict(self,x):
        if not self._is_fit: raise RuntimeError("fit must be called before predict.")
        mean,std=self.model.predict(np.asarray(x,dtype=float),return_std=True)
        return np.asarray(mean),np.maximum(np.asarray(std),1e-12)
