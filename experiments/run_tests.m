addpath(genpath(pwd));

n  = 1000;              % poi 2 e 100000
x0 = ones(n, 1);
problems = {'nondiag', 'diag'};
betas    = {'PR', 'FR'};   % NLCG: PR per nondiag, FR per diag

% Intestazione della tabella
fprintf('%-7s | %-6s | %-5s | %-9s | %-18s | %-6s | %-9s | %-7s\n', ...
    'Problem', 'h', 'Mode', 'Method', 'Flag', 'Iters', 'Grad', 'Time');
fprintf('%s\n', repmat('-', 1, 88));

for k = 1:2
    for h = [1e-4, 1e-8, 1e-12]
        for mode = {'exact', 'fd'}
            F = @(x) finite_diff(x, problems{k}, h, mode{1}, 5);

            opts = struct('max_iters', 20000);
            [~, ~, s1] = modified_newton(F, x0, opts);

            opts = struct('method', betas{k}, 'max_iters', 20000);
            [~, ~, s2] = nonlinear_conj_grad(F, x0, opts);

            % Abbinamento esplicito tra risultati e nome del metodo
            solvers = {s1, s2};
            names   = {'ModNewton', ['NLCG-' betas{k}]};

            for i = 1:2
                s = solvers{i};
                fprintf('%-7s | %.0e  | %-5s | %-9s | %-18s | %6d | %.2e  | %.3fs\n', ...
                    problems{k}, h, mode{1}, names{i}, s.flag, s.iters, s.grad_norm, s.time);
            end
        end
    end
    fprintf('%s\n', repmat('-', 1, 88)); % Separatore tra nondiag e diag
end
