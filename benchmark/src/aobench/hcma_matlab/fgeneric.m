function Fvalue = fgeneric(x, varargin)
% Stands in for BBOB's fgeneric.m, so the authors' HCMA evaluates our task (aobench.hcma_orig).
% fgeneric(X) evaluates the columns of X through the Python Bridge; 'ftarget' is f_opt + 1e-8 and
% 'fbest' the best noise-free value so far, as in BBOB; 'evaluations' counts every evaluation.
global AOB
if ischar(x)
    switch lower(x)
        case 'ftarget',     Fvalue = AOB.ftarget;
        case {'fbest', 'best'}, Fvalue = AOB.fbest;
        case 'evaluations', Fvalue = AOB.n;
        otherwise,          Fvalue = [];
    end
    return
end
if size(x, 1) == 1 && AOB.dim > 1
    x = x';
end
Fvalue = zeros(1, size(x, 2));
for j = 1:size(x, 2)
    if AOB.n >= AOB.budget
        error('aobench:budget', 'budget spent');
    end
    r = cell(AOB.bridge.evaluate(py.list(num2cell(x(:, j)'))));
    AOB.n = AOB.n + 1;
    Fvalue(j) = double(r{1});
    AOB.fbest = min(AOB.fbest, double(r{2}));
end
end
