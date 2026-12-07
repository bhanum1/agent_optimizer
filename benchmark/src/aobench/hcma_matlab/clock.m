function c = clock()
% Stands in for MATLAB's clock, so the authors' HCMA can be run again (aobench.hcma_orig). Their
% CMA-ES seeds randn with sum(100*clock) at every restart, and again for every hyperparameter search
% of the surrogate; clock is used otherwise only to time logging, which is off. This one is a
% different date vector at each call, fixed by the campaign's seed: sum(100*clock) is
% 202600 + 1e5 * seed + (number of the call).
global AOB
persistent k
if isempty(k), k = 0; end
k = k + 1;
c = [2013 7 6 0 0 AOB.seed * 1000 + k / 100];
end
