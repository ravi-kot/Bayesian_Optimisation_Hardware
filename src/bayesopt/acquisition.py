"""Acquisition functions used to select the next expensive experiment."""
import numpy as np
from scipy.stats import norm
def expected_improvement(mean,std,best_observed,xi=0.01):
    mean=np.asarray(mean,dtype=float); std=np.asarray(std,dtype=float)
    improvement=mean-best_observed-xi; safe_std=np.maximum(std,1e-12); z=improvement/safe_std
    ei=improvement*norm.cdf(z)+safe_std*norm.pdf(z)
    return np.where(std>1e-12,np.maximum(ei,0.),0.)
def upper_confidence_bound(mean,std,beta=2.0):
    if beta<0: raise ValueError("beta must be non-negative.")
    return np.asarray(mean,dtype=float)+beta*np.asarray(std,dtype=float)
