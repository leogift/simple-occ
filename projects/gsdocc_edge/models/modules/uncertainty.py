#---------------------------------------------------------------------------------------#
# Learned multi-task loss weighting (Kendall et al., CVPR 2018).                        #
#---------------------------------------------------------------------------------------#
"""Uncertainty-based loss balancing.

Hand-tuned loss weights break whenever a term's scale changes -- enabling focal
made the classification term 19.5x smaller than CE at init, so a weight of 100
silently meant something else. This module learns one log-variance per term:

    L = sum_i ( exp(-s_i) * L_i + s_i ),   s_i = log sigma_i^2

A term that is getting worse (or is inherently noisy) increases its ``s_i``,
which down-weights it and pays a matching penalty; a term that is easy to
improve decreases it. At ``s = 0`` the total is exactly ``sum_i L_i``, so the
balancer starts neutral.

Training only: the head's loss is not part of the export graph.
"""
import torch
import torch.nn as nn


class UncertaintyWeighting(nn.Module):

    def __init__(self, names, init=0.0, sigma_caps=None, freeze_terms=None):
        """``init`` may be a scalar or one value per term.

        ``log_var_i = init_i`` means the effective initial weight is
        ``exp(-init_i)``. Passing ``log(1 / w_i)`` therefore starts the balancer
        exactly at the config's hand-set weights, and it learns from there --
        that is how a config weight stays meaningful under uncertainty
        weighting instead of being silently discarded.
        """
        super().__init__()
        self.names = list(names)
        if isinstance(init, (int, float)):
            init = [float(init)] * len(self.names)
        init = torch.as_tensor(init, dtype=torch.float32)
        if init.numel() != len(self.names):
            raise ValueError('init has %d values for %d terms'
                             % (init.numel(), len(self.names)))
        self.log_var = nn.Parameter(init.clone())
        # Optional upper bound on sigma (lower bound on the effective weight
        # exp(-s)): prevents one term from being switched off for good.
        self.sigma_caps = dict(sigma_caps or {})
        self.freeze_terms = set(freeze_terms or ())

    def forward(self, losses):
        """``losses``: dict name -> scalar tensor. Returns (total, per-term)."""
        total = None
        terms = {}
        for i, name in enumerate(self.names):
            if name not in losses:
                continue
            s = self.log_var[i]
            if name in self.freeze_terms:
                s = s.detach()
            if name in self.sigma_caps:
                s = torch.clamp(s, max=float(self.sigma_caps[name]))
            term = torch.exp(-s) * losses[name] + torch.relu(s) + torch.sigmoid(s)
            terms[name] = term
            total = term if total is None else total + term
        if total is None:
            raise KeyError('none of %s present in %s'
                           % (self.names, sorted(losses)))
        return total, terms

    def sigmas(self):
        """Effective weights exp(-s), with the caps applied (what forward uses)."""
        out = {}
        for i, n in enumerate(self.names):
            s = self.log_var[i]
            if n in self.sigma_caps:
                s = torch.clamp(s, max=float(self.sigma_caps[n]))
            out[n] = float(torch.exp(-s).detach())
        return out
