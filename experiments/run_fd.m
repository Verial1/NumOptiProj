% Point 4 of Assignment 1.1: finite differences, suggested starting point.
% Same parameters as in the exact-derivative runs (chosen from compare_configs).
root = fileparts(fileparts(mfilename('fullpath')));   % project folder
addpath(genpath(root));

n_list  = [2, 1000, 1e5];
h_list  = [1e-12, 1e-8, 1e-4];
modes   = {'exact', 'fd'};     % 'exact': exact gradient, FD Hessian
% 'fd'   : FD gradient, FD Hessian
p       = 5;
tol     = 1e-6;
c1      = 1e-4;
problems = {'nondiag', 'diag'};
nlcg_variant = struct('nondiag', 'FR', 'diag', 'PR');

results = [];
for n = n_list
    x0 = ones(n, 1);
    for k = 1:numel(problems)
        prob = problems{k};
        for method = {'Newton', nlcg_variant.(prob)}
            method = method{1};
            rho = choose_rho(prob, method, n);
            for mode = modes
                % NLCG never uses the Hessian: with the exact gradient it
                % is identical for every h, so it is run only once.
                if ~strcmp(method, 'Newton') && strcmp(mode{1}, 'exact')
                    hs = NaN;
                else
                    hs = h_list;
                end
                for h = hs
                    if isnan(h), h_used = 1e-8; else, h_used = h; end
                    F = @(x) finite_diff(x, prob, h_used, mode{1}, p);
                    opts = struct('tol', tol, 'rho', rho, 'c1', c1);
                    if strcmp(method, 'Newton')
                        opts.max_iters = 100;
                        [~, f_val, s] = modified_newton(F, x0, opts);
                    else
                        opts.max_iters = 5000;
                        opts.method = method;
                        [~, f_val, s] = nonlinear_conj_grad(F, x0, opts);
                    end
                    row = struct('problem', string(prob), 'n', n, ...
                        'method', string(method), 'grad', string(mode{1}), ...
                        'h', h, 'rho', rho, 'flag', string(s.flag), ...
                        'iters', s.iters, 'grad_norm', s.grad_norm, ...
                        'f_val', f_val, 'time', s.time);
                    results = [results; row];
                    fprintf('%-7s n=%-6d %-6s grad=%-5s h=%.0e %-17s it=%5d g=%.2e t=%.2f\n', ...
                        prob, n, method, mode{1}, h, s.flag, s.iters, s.grad_norm, s.time);
                    writetable(struct2table(results, 'AsArray', true), ...
                        fullfile(root, 'experiments', 'fd_results.csv'));
                end
            end
        end
    end
end

function rho = choose_rho(prob, method, n)
% Backtracking factor chosen with the exact-derivative grid search.
if strcmp(method, 'Newton')
    rho = 0.5;
elseif strcmp(prob, 'nondiag')          % FR
    rho = 0.5 + 0.3 * (n > 2);          % 0.5 (n=2), 0.8 otherwise
else                                    % PR on the diagonal function
    if n == 1000, rho = 0.8; else, rho = 0.5; end
end
end