% Compare preconditioners for NLCG (exact derivatives, suggested starting point)
% The unpreconditioned runs are already in config_results.csv.
root = fileparts(fileparts(mfilename('fullpath')));   % project folder
addpath(genpath(root));

n_list   = [2, 1000, 1e5];
rho_list = [0.5, 0.8];
c1       = 1e-4;
tol      = 1e-6;
p        = 5;

problems = {'nondiag', 'diag'};
functions = {@f_nondiag, @(x) f_diag(x, p)};
variant   = {'FR', 'PR'};                       % NLCG variant for each function
preconds  = {{'ichol', 'laplace2'}, {'diag'}};  % preconditioners for each function

results = [];
for n = n_list
    x0 = ones(n, 1);
    for k = 1:numel(problems)
        for pc = preconds{k}
            for rho = rho_list
                opts = struct('tol', tol, 'rho', rho, 'c1', c1, ...
                    'max_iters', 5000, 'method', variant{k}, 'precond', pc{1});
                [~, f_val, s] = nonlinear_conj_grad(functions{k}, x0, opts);
                row = struct('problem', string(problems{k}), 'n', n, ...
                    'method', string(variant{k}), 'precond', string(pc{1}), ...
                    'rho', rho, 'c1', c1, 'flag', string(s.flag), ...
                    'iters', s.iters, 'grad_norm', s.grad_norm, ...
                    'f_val', f_val, 'time', s.time);
                results = [results; row];
                fprintf('%-7s n=%-6d %s %-8s rho=%.1f %-17s it=%5d g=%.2e t=%.2f\n', ...
                    problems{k}, n, variant{k}, pc{1}, rho, s.flag, s.iters, s.grad_norm, s.time);
                writetable(struct2table(results, 'AsArray', true), ...
                    fullfile(root, 'experiments', 'precond_results.csv'));
            end
        end
    end
end