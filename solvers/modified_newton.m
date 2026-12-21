function [x, f_val, stats] = modified_newton(f_handle, x0, opts)
% MODIFIED_NEWTON Solves unconstrained optimization problems using
% Modified Newton method with Backtracking Line Search.
%
%   [x, f_val, stats] = modified_newton(f_handle, x0, opts)
%
%   Inputs:
%       f_handle - Function handle returning function value, gradient, and Hessian:
%               [f, g, H] = f_handle(x)
%       x0    - Initial point vector (n x 1)
%       opts  - (Optional) Structure with solver options:
%                   opts.tol       - Absolute gradient norm tolerance (default: 1e-6)
%                   opts.max_iters - Maximum iterations (default: 1000)
%                   opts.tau0      - Initial regularization parameter tau (default: 1e-3)
%                   opts.beta      - Expansion factor for tau if H is not positive definite (default: 2.0)
%                   opts.alpha0    - Initial step length for backtracking (default: 1.0)
%                   opts.rho       - Backtracking contraction factor (default: 0.5)
%                   opts.c1        - Armijo condition parameter (default: 1e-4)
%                   opts.save_path - Save trajectory history x (default: false)
%
%   Outputs:
%       x     - Final minimizer point vector
%       f_val - Final objective function scalar value
%       stats - Structure with execution metrics:
%                   stats.flag        - 'converged', 'max_iters_reached', or 'failed'
%                   stats.iters       - Total number of iterations executed
%                   stats.grad_norm   - Final norm of the gradient ||g||
%                   stats.time        - Execution time in seconds
%                   stats.f_hist      - History of function values per iteration
%                   stats.g_norm_hist - History of gradient norms per iteration
%                   stats.path        - Trajectory history matrix (if opts.save_path=true)

    % Parse input options and assign defaults
    if nargin < 3, opts = struct(); end

    n = length(x0);
    tol       = get_opt(opts, 'tol', 1e-6);
    max_iters = get_opt(opts, 'max_iters', 1000);
    tau0      = get_opt(opts, 'tau0', 1e-3);
    beta      = get_opt(opts, 'beta', 2.0);
    alpha0    = get_opt(opts, 'alpha0', 1.0);
    rho       = get_opt(opts, 'rho', 0.5);
    c1        = get_opt(opts, 'c1', 1e-4);
    save_path = get_opt(opts, 'save_path', false);

    % Start execution timer
    tic;

    % Initial evaluation
    x = x0(:); % Ensure column vector
    [f_val, g, H] = f_handle(x);
    g_norm = norm(g);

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

        % Check for positive definiteness and modify Hessian: H_mod = H + tau * I
        % Attempt Cholesky factorization to verify positive definiteness
        tau = 0;
        H_mod = H;
        [~, p_chol] = chol(H_mod);

        if p_chol ~= 0 % not equal
            % Matrix H is not positive definite; compute initial shift tau
            min_diag = min(diag(H));
            if min_diag <= 0
                tau = max(tau0, -min_diag + tau0);
            else
                tau = tau0;
            end

            % Increase tau exponentially until H + tau * I is positive definite
            while true
                H_mod = H + spdiags(repmat(tau, n, 1), 0, n, n);
                [~, p_chol] = chol(H_mod);
                if p_chol == 0
                    break;
                end
                tau = max(tau * beta, 1e-3);
            end
        end

        % Compute Modified Newton direction: d = - H_mod \ g
        d = - (H_mod \ g);

        % Ensure direction is a descent direction; fallback to steepest descent if needed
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

        % Update variables for next iteration (compute new Hessian)
        x = x_next;
        f_val = f_next;
        g = g_next;
        g_norm = g_next_norm;

        [~, ~, H] = f_handle(x);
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