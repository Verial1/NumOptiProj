function [x, f_val, stats] = nonlinear_conj_grad(f_handle, x0, opts)
% NONLINEAR_CONJ_GRAD Solves unconstrained optimization problems using
% Nonlinear Conjugate Gradient method (Fletcher-Reeves or Polak-Ribiere).
%
%   [x, f_val, stats] = nonlinear_conj_grad(f_handle, x0, opts)
%
%   Inputs:
%       f_handle - Function handle returning function value and gradient: [f, g] = f_handle(x)
%       x0    - Initial point vector (n x 1)
%       opts  - (Optional) Structure with solver options:
%                   opts.method       - 'PR' (Polak-Ribiere, default) or 'FR' (Fletcher-Reeves)
%                   opts.tol          - Absolute gradient norm tolerance (default: 1e-6)
%                   opts.max_iters    - Maximum iterations (default: 10000)
%                   opts.restart_freq - Frequency of restarts (default: n)
%                   opts.alpha0       - Initial step length for backtracking (default: 1.0)
%                   opts.rho          - Backtracking contraction factor (default: 0.5)
%                   opts.c1           - Armijo condition parameter (default: 1e-4)
%                   opts.save_path    - Save trajectory history x (default: false)
%
%   Outputs:
%       x     - Final minimizer point vector
%       f_val - Final objective function scalar value
%       stats - Structure with execution metrics:
%                   stats.flag        - 'converged', 'max_iters_reached', or 'stagnated'
%                   stats.iters       - Total number of iterations executed
%                   stats.grad_norm   - Final norm of the gradient ||g||
%                   stats.time        - Execution time in seconds
%                   stats.f_hist      - History of function values per iteration
%                   stats.g_norm_hist - History of gradient norms per iteration
%                   stats.path        - Trajectory history matrix (if opts.save_path=true)

    % Parse input options and assign defaults
    if nargin < 3, opts = struct(); end

    n = length(x0);
    method       = get_opt(opts, 'method', 'PR');
    tol          = get_opt(opts, 'tol', 1e-6);
    max_iters    = get_opt(opts, 'max_iters', 1000);
    restart_freq = get_opt(opts, 'restart_freq', n);
    alpha0       = get_opt(opts, 'alpha0', 1.0);
    rho          = get_opt(opts, 'rho', 0.5);
    c1           = get_opt(opts, 'c1', 1e-4);
    save_path    = get_opt(opts, 'save_path', false);

    % Start execution timer
    tic;

    % Initial evaluation
    x = x0(:); % Ensure column vector
    [f_val, g] = f_handle(x);
    g_norm = norm(g);

    % Initial search direction: steepest descent
    d = -g;

    % Preallocate metrics history
    f_hist      = zeros(max_iters + 1, 1);
    g_norm_hist = zeros(max_iters + 1, 1);

    f_hist(1)      = f_val;
    g_norm_hist(1) = g_norm;

    if save_path
        path_hist = zeros(n, max_iters + 1);
        path_hist(:, 1) = x;
    else
        path_hist = [];
    end

    iter = 0;
    status = 'max_iters_reached';

    % Main optimization loop
    while iter < max_iters
        % Check stopping criterion based on gradient norm
        if g_norm <= tol
            status = 'converged';
            break;
        end

        % Safeguard, not in lecture notes. Ensures a descent direction;
        % in practice, resetting to steepest descent prevents Armijo backtracking from stalling.
        if g' * d >= 0
            d = -g;
        end

        % Perform line search using Backtracking with Armijo condition
        [alpha, x_next, f_next, g_next, ~] = backtracking_armijo(f_handle, x, d, g, alpha0, rho, c1);

        g_next_norm = norm(g_next);
        iter = iter + 1;

        % Store metric histories
        f_hist(iter + 1)      = f_next;
        g_norm_hist(iter + 1) = g_next_norm;

        if save_path
            path_hist(:, iter + 1) = x_next;
        end

        % Compute beta parameter for Conjugate Direction update
        if strcmp(method, 'FR')
            % Fletcher-Reeves formula
            beta = (g_next' * g_next) / (g' * g);
        else
            % Polak-Ribiere formula (classic lecture version)
            y = g_next - g;
            beta = (g_next' * y) / (g' * g);
            % Practical heuristic, not in lecture notes!!! Should we use it?
            % PR+ truncation (max(0, beta)) is commonly used in practice 
            % to prevent negative beta and poor directions.
            % beta = max(0, beta);
        end

        % Practical heuristic, not in lecture notes!!! Should we use it?
        % Periodic restart and Powell orthogonality check: in practice, 
        % clearing direction memory helps recover when inexact line search 
        % degrades conjugacy/orthogonality.
        % if mod(iter, restart_freq) == 0 || (abs(g_next' * g) / (g_next_norm^2) >= 0.2)
        %     beta = 0;
        % end

        % Update search direction: d_{k+1} = -g_{k+1} + beta * d_k
        d = -g_next + beta * d;

        % Prepare variables for next iteration
        x      = x_next;
        f_val  = f_next;
        g      = g_next;
        g_norm = g_next_norm;
    end

    elapsed_time = toc;

    % Populate output metrics structure
    stats.flag        = status;
    stats.iters       = iter;
    stats.grad_norm   = g_norm;
    stats.time        = elapsed_time;
    stats.f_hist      = f_hist(1:iter + 1);
    stats.g_norm_hist = g_norm_hist(1:iter + 1);
    if save_path
        stats.path    = path_hist(:, 1:iter + 1);
    else
        stats.path    = [];
    end
end

% Local helper function to set options with fallback default values
function val = get_opt(opts, field, default_val)
    if isfield(opts, field) && ~isempty(opts.(field))
        val = opts.(field);
    else
        val = default_val;
    end
end