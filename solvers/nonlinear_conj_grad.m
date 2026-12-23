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
%                   opts.precond      - Preconditioner: 'none' (default), 'diag'
%                                       (|diagonal of the Hessian|), 'ichol'
%                                       (incomplete Cholesky of the Hessian at x0),
%                                       'laplace2' (M = T^2, T = 1D discrete Laplacian)
%                   opts.precond_refresh - Rebuild M every this many iterations
%                                       (default: 1 for 'diag', never otherwise)
%                   opts.delta        - Lower bound on |H_kk| for 'diag' (default: 1e-6)
%
%   With a preconditioner, f_handle must also return the Hessian as a third
%   output: [f, g, H] = f_handle(x).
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
    precond      = get_opt(opts, 'precond', 'none');
    delta        = get_opt(opts, 'delta', 1e-6);
    if strcmp(precond, 'diag')
        refresh = get_opt(opts, 'precond_refresh', 1);
    else
        refresh = get_opt(opts, 'precond_refresh', Inf);
    end

    % Start execution timer
    tic;

    % Initial evaluation
    x = x0(:); % Ensure column vector
    [f_val, g] = f_handle(x);
    g_norm = norm(g);

    % Preconditioner: apply_Minv(g) returns M^{-1} g (identity if 'none')
    apply_Minv = build_precond(precond, f_handle, x, delta);
    z = apply_Minv(g);

    % Initial search direction: (preconditioned) steepest descent
    d = -z;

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
            d = -z;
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

        % Refresh the preconditioner if due, then precondition the new gradient
        if isfinite(refresh) && mod(iter, refresh) == 0
            apply_Minv = build_precond(precond, f_handle, x_next, delta);
        end
        z_next = apply_Minv(g_next);

        % Compute beta parameter for Conjugate Direction update
        % (with M = I these are the standard formulas)
        if strcmp(method, 'FR')
            % Fletcher-Reeves formula
            beta = (g_next' * z_next) / (g' * z);
        else
            % Polak-Ribiere formula (classic lecture version)
            beta = (g_next' * (z_next - z)) / (g' * z);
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
        d = -z_next + beta * d;

        % Prepare variables for next iteration
        x      = x_next;
        f_val  = f_next;
        g      = g_next;
        z      = z_next;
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
% Local helper: builds a function handle computing M^{-1} * v
function apply_Minv = build_precond(type, f_handle, x, delta)
    n = length(x);
    switch type
        case 'none'
            apply_Minv = @(v) v;

        case 'diag'
            % Diagonal of |H|, bounded away from zero to stay positive definite
            [~, ~, H] = f_handle(x);
            m = max(abs(full(diag(H))), delta);
            apply_Minv = @(v) v ./ m;

        case 'ichol'
            % Incomplete Cholesky of the Hessian, M = L*L'. Increase the
            % diagonal compensation until the factorization succeeds.
            [~, ~, H] = f_handle(x);
            H = sparse((H + H') / 2);
            L = [];
            for diagcomp = [0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1]
                try
                    L = ichol(H, struct('type', 'nofill', 'diagcomp', diagcomp));
                    break;
                catch
                end
            end
            if isempty(L)
                error('nonlinear_conj_grad: ichol failed for every diagonal compensation.');
            end
            apply_Minv = @(v) L' \ (L \ v);

        case 'laplace2'
            % M = T^2, T = tridiag(1,-2,1): Cholesky of -T computed once
            e = ones(n, 1);
            A = spdiags([-e, 2*e, -e], -1:1, n, n);
            L = chol(A, 'lower');
            solveA = @(v) L' \ (L \ v);
            apply_Minv = @(v) solveA(solveA(v));

        otherwise
            error('nonlinear_conj_grad: unknown preconditioner "%s".', type);
    end
end
