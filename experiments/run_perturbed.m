% Assignment 1.1 - Point 5: Robustness test from perturbed starting point x_tilde
% For each function and dimension n in {2, 10^3, 10^5}, generate
% x_tilde (how to compute in assignment notes). 
% Run the selected methods across all three
% derivative cases:
%   1) exact gradient, exact Hessian
%   2) exact gradient, FD-approximated Hessian
%   3) FD-approximated gradient, FD-approximated Hessian
% keeping the same solver parameters (Point 3) and FD step sizes h (Point 4).

root = fileparts(fileparts(mfilename('fullpath')));   % project root folder
addpath(genpath(root));

%% 1. Initial Setup and Random Seed
min_student_id = 315177;   % Minimum Student ID in our team
rng(min_student_id);       % Set random seed once at the beginning

n_list    = [2, 1000, 1e5];
p         = 5;
tol       = 1e-6;
c1        = 1e-4;
problems  = {'nondiag', 'diag'};
exact_fns = {@f_nondiag, @(x) f_diag(x, p)};
nlcg_variant = struct('nondiag', 'FR', 'diag', 'PR');

% Load the best x_hat vectors saved from Point 3
load(fullfile(root, 'experiments', 'best_x_hat.mat'), 'best_x');

% The 3 derivative cases required:
%   1) exact grad, exact Hessian
%   2) exact grad, FD Hessian
%   3) FD grad, FD Hessian
cases = {
    'true', 'true';
    'true', 'FD';
    'FD',   'FD'
};

%% 2. Main Loop
results = [];

for n = n_list
    x_bar = ones(n, 1);   % suggested starting point from the assignment

    for k = 1:numel(problems)
        prob  = problems{k};
        key   = sprintf('%s_%d', prob, n); % Name of the problem to recover from best_x
        x_hat = best_x.(key).x_hat;

        % Generate x_tilde ~ N(x_bar, (||x_bar - x_hat|| / 3) * I_n)
        sigma   = sqrt(norm(x_bar - x_hat) / 3);
        x_tilde = x_bar + sigma * randn(n, 1);

        fprintf('\n=== %s | n = %d | ||x_bar - x_hat|| = %.4e | sigma = %.4e ===\n', ...
            prob, n, norm(x_bar - x_hat), sigma);

        for method = {'Newton', nlcg_variant.(prob)}
            method = method{1};
            rho = choose_rho(prob, method, n);

            for c = 1:size(cases, 1)
                grad_mode = cases{c, 1};
                hess_mode = cases{c, 2};

                % Select function handle and h values based on Point 4 results
                if strcmp(grad_mode, 'true') && strcmp(hess_mode, 'true')
                    F      = exact_fns{k};
                    h_grad = NaN;
                    h_H    = NaN;
                elseif strcmp(grad_mode, 'true') && strcmp(hess_mode, 'FD')
                    h_used = choose_h(prob, method, n, 'exact');
                    h_grad = NaN;
                    if strcmp(method, 'Newton')
                        h_H = h_used;
                    else
                        h_H = NaN;   % NLCG does not use the Hessian
                    end
                    F = @(x) finite_diff(x, prob, h_used, 'exact', p); % Handle for exact gradient and FD hessian
                else   % FD grad, FD Hessian
                    h_used = choose_h(prob, method, n, 'fd');
                    h_grad = h_used;
                    if strcmp(method, 'Newton')
                        h_H = h_used;
                    else
                        h_H = NaN;   % NLCG does not use the Hessian
                    end
                    F = @(x) finite_diff(x, prob, h_used, 'fd', p); % Handle for FD gradient and FD hessian
                end

                % Initiate struct for parameters and run methods
                opts = struct('tol', tol, 'rho', rho, 'c1', c1);
                if strcmp(method, 'Newton')
                    opts.max_iters = 100;
                    [~, f_val, s] = modified_newton(F, x_tilde, opts);
                else
                    opts.max_iters = 5000;
                    opts.method = method;
                    [~, f_val, s] = nonlinear_conj_grad(F, x_tilde, opts);
                end

                row = struct( ...
                    'problem',   string(prob), ...
                    'n',         n, ...
                    'method',    string(method), ...
                    'grad_mode', string(grad_mode), ...
                    'hess_mode', string(hess_mode), ...
                    'h_grad',    h_grad, ...
                    'h_H',       h_H, ...
                    'rho',       rho, ...
                    'grad_norm', s.grad_norm, ...
                    'iters',     s.iters, ...
                    'max_iters', opts.max_iters, ...
                    'flag',      string(s.flag), ...
                    'f_val',     f_val, ...
                    'time',      s.time);

                results = [results; row];

                fprintf('  %-6s [g=%-4s, H=%-4s] h_g=%-7.0e h_H=%-7.0e it=%5d/%-5d grad=%.2e %-17s t=%.2fs\n', ...
                    method, grad_mode, hess_mode, h_grad, h_H, s.iters, opts.max_iters, ...
                    s.grad_norm, s.flag, s.time);

                % Save results into table
                writetable(struct2table(results, 'AsArray', true), ...
                    fullfile(root, 'experiments', 'perturbed_results.csv'));
            end
        end
    end
end

%% Helper functions
function rho = choose_rho(prob, method, n)
% Backtracking factor chosen with the exact-derivative grid search (Point 3).
    if strcmp(method, 'Newton')
        rho = 0.5;
    elseif strcmp(prob, 'nondiag')          % FR
        rho = 0.5 + 0.3 * (n > 2);          % 0.5 (n=2), 0.8 otherwise
    else                                    % PR on the diagonal function
        if n == 1000, rho = 0.8; else, rho = 0.5; end
    end
end

function h = choose_h(prob, method, n, mode)
% Best FD step size h selected from Point 4 (fd_results.csv).
    if strcmp(method, 'Newton')
        if strcmp(prob, 'nondiag') && n == 2
            h = 1e-8;   % lowest grad_norm (1.5962e-10) for both exact and fd
        else
            h = 1e-4;   % best overall accuracy and convergence for all other Newton cases
        end
    else
        % NLCG (FR on nondiag, PR on diag): 1e-8 gives the cleanest gradient match
        h = 1e-8;
    end
end