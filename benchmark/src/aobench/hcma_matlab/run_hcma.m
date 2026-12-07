function run_hcma(task, seed, out, python, pypaths, box, keep, keep_after)
% One campaign of the authors' HCMA on one of our tasks (aobench.hcma_orig): their Adapter.m loop
% for one function instance, with exp1.m's settings (their BBOB 2013 runs). box = 1 keeps every
% evaluation in [-5, 5]^d: BOBYQA in place of NEWUOA, and CMA-ES's own bounds (xacmes_box.m).
% Each switch its rules make is logged ('switch newuoa <evaluations so far>', 'switch step ...').
% keep, for the decision counterfactuals (box only): 'newuoa' keeps BOBYQA, restarted, to the end of
% the budget; 'step' never stops STEP from the switch at keep_after evaluations on; '' is HCMA.
global settings AOB
pyenv('Version', python);
for i = numel(pypaths):-1:1
    insert(py.sys.path, int32(0), pypaths{i});
end
AOB = struct();
AOB.bridge = py.aobench.hcma_orig.Bridge(task, int32(seed), logical(box));
AOB.budget = double(AOB.bridge.budget);
AOB.ftarget = double(AOB.bridge.f_opt) + 1e-8;
AOB.fbest = Inf;
AOB.n = 0;
AOB.dim = double(AOB.bridge.task.dim);
AOB.seed = double(seed);
if nargin < 7, keep = ''; keep_after = Inf; end
AOB.keep = keep;
AOB.keep_after = double(keep_after);
rng(seed + 1, 'twister');

% exp1.m
settings = struct();
settings.BIPOP = 1; settings.newRestartRules = 0; settings.noisy = 0; settings.CMAactive = 1;
settings.withFileDisp = 0; settings.withSurr = 1; settings.modelType = 1;
settings.withModelEnsembles = 0; settings.withModelOptimization = 1; settings.hyper_lambda = 20;
settings.iSTEPminForHyperOptimization = 1; settings.MaxEvals = '1e6*dim';
settings.MaxEvalsWithSurrogate = '1e4*20'; settings.lambdaMult = 1; settings.muMult = 1;
settings.largeLambdaMinIter = 3; settings.withDisp = 0; settings.maxStepts = 20;
settings.maxerr = 0.45; settings.alpha = 0.20; settings.iterstart = 10;

dim = AOB.dim;
MAX_EVAL = AOB.budget;
try
    % Adapter.m: NEWUOA for 10 dim evaluations, then x-ACM-ES restarts.
    maxevals = dim * 10; rhobegin = 10; rhoend = 1e-16; npt = 2*dim + 1; evalstotal = 0;
    if strcmp(keep, 'newuoa'), maxevals = MAX_EVAL; end
    while evalstotal < maxevals && (fgeneric('fbest') - fgeneric('ftarget') > 0)
        xinit = -4 + 8*rand(dim, 1);
        if box  % BOBYQA, NEWUOA for bounds, run in Python on the same bridge
            nevals = double(AOB.bridge.bobyqa(py.list(num2cell(xinit')), int32(maxevals - evalstotal)));
            AOB.n = AOB.n + nevals;
            AOB.fbest = double(AOB.bridge.fbest_true);
        else
            [~, ~, nevals] = newuoa('MyFuncGeneric', dim, maxevals - evalstotal, fgeneric('ftarget'), xinit, rhobegin, rhoend, npt);
        end
        evalstotal = evalstotal + nevals;
    end
    if AOB.n < MAX_EVAL && (fgeneric('fbest') - fgeneric('ftarget') > 0)
        fprintf('switch newuoa %d\n', AOB.n);
    end
    settings.iglobalrun = 0;
    while (fgeneric('evaluations') < MAX_EVAL) && (fgeneric('fbest') - fgeneric('ftarget') > 0)
        settings.iglobalrun = settings.iglobalrun + 1;
        if box
            xacmes_box('MyFunc', dim, MAX_EVAL - fgeneric('evaluations'));
        else
            xacmes('MyFunc', dim, MAX_EVAL - fgeneric('evaluations'));
        end
    end
catch e
    if ~strcmp(e.identifier, 'aobench:budget') && ~contains(e.message, 'budget spent')
        rethrow(e);
    end
end
fprintf('%d evaluations (%d outside the box, by at most %.2g), best noise-free %.3g above f_opt\n', AOB.n, double(AOB.bridge.outside), max(0, double(AOB.bridge.excess)), AOB.fbest - double(AOB.bridge.f_opt));
AOB.bridge.save(out);
end
