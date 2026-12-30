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
best_x = struct();   % struttura per salvare i migliori x_hat

for n = n_list
    x0 = ones(n, 1);
    for k = 1:numel(names)
        % chiave univoca per (funzione, dimensione)
        key = sprintf('%s_%d', names{k}, n);
        best_grad = inf;
        best_sol  = [];
        best_method = '';

        for m = 1:numel(methods)
            for rho = rho_list
                for c1 = c1_list
                    opts = struct('tol', tol, 'rho', rho, 'c1', c1);
                    if strcmp(methods{m}, 'Newton')
                        opts.max_iters = 100;
                        [x_sol, f_val, s] = modified_newton(functions{k}, x0, opts);
                    else
                        opts.max_iters = 5000;
                        opts.method = methods{m};
                        [x_sol, f_val, s] = nonlinear_conj_grad(functions{k}, x0, opts);
                    end

                    % aggiorna x_hat se questo gradiente è più piccolo
                    if isfinite(s.grad_norm) && s.grad_norm < best_grad
                        best_grad   = s.grad_norm;
                        best_sol    = x_sol;
                        best_method = methods{m};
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

        % memorizza il vincitore per questa combinazione (k, n)
        best_x.(key).x_hat     = best_sol;
        best_x.(key).grad_norm = best_grad;
        best_x.(key).method    = best_method;
    end
end

T = struct2table(results, 'AsArray', true);
writetable(T, fullfile(root, 'experiments', 'config_results.csv'));

% salva i vettori x_hat in un file .mat separato
save(fullfile(root, 'experiments', 'best_x_hat.mat'), 'best_x');