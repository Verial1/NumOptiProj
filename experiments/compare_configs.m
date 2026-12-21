% Compare solver configurations (exact derivatives, suggested starting point)
root = fileparts(fileparts(mfilename('fullpath')));   % project folder
addpath(genpath(root));

n_list   = [2, 1000, 1e5];     
rho_list = [0.5, 0.8];         % backtracking contraction factor
c1_list  = [1e-4, 1e-3];       % Armijo parameter
tol      = 1e-6;

p = 5;
names     = {'nondiag', 'diag'};
functions = {@f_nondiag, @(x) f_diag(x, p)};
methods   = {'Newton', 'PR', 'FR'};

results = [];
for n = n_list
    x0 = ones(n, 1);
    for k = 1:numel(names)
        for m = 1:numel(methods)
            for rho = rho_list
                for c1 = c1_list
                    opts = struct('tol', tol, 'rho', rho, 'c1', c1);
                    if strcmp(methods{m}, 'Newton')
                        opts.max_iters = 100;
                        [~, f_val, s] = modified_newton(functions{k}, x0, opts);
                    else
                        opts.max_iters = 5000;
                        opts.method = methods{m};
                        [~, f_val, s] = nonlinear_conj_grad(functions{k}, x0, opts);
                    end
                    row = struct('problem', string(names{k}), 'n', n, ...
                        'method', string(methods{m}), 'rho', rho, 'c1', c1, ...
                        'flag', string(s.flag), 'iters', s.iters, ...
                        'grad_norm', s.grad_norm, 'f_val', f_val, 'time', s.time);
                    results = [results; row];
                    fprintf('%-7s n=%-6d %-6s rho=%.1f c1=%.0e %-17s it=%5d grad=%.2e t=%.2f\n', ...
                        names{k}, n, methods{m}, rho, c1, s.flag, s.iters, s.grad_norm, s.time);
                end
            end
        end
    end
end

T = struct2table(results, 'AsArray', true);
writetable(T, fullfile(root, 'experiments', 'config_results.csv'));

