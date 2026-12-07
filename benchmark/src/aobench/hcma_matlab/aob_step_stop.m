function use = aob_step_stop(rule)
% Called by xacmes_box.m where the authors' code stops STEP (aobench.hcma_orig): rule 1, STEP's
% combined point got worse; rule 2, after its minimum iterations STEP is worse than the best so far.
% Logs the switch, and stops STEP (returns 0) unless this campaign is the counterfactual that keeps
% STEP on from this switch (keep = 'step', at or after keep_after evaluations).
global AOB
fprintf('switch step %d rule %d\n', AOB.n, rule);
use = double(strcmp(AOB.keep, 'step') && AOB.n >= AOB.keep_after);
end
