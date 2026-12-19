function [alpha, x_new, f_new, g_new, ls_iters] = backtracking_armijo(f_obj, x, d, g, alpha0, rho, c1, max_ls_iters)
% BACKTRACKING_ARMIJO Performs Backtracking Line Search with Armijo condition.
%
%   [alpha, x_new, f_new, g_new, ls_iters] = backtracking_armijo(f_obj, x, d, g, alpha0, rho, c1, max_ls_iters)
%
%   Inputs:
%       f_obj        - Function handle that returns f (and optionally g): [f, g] = f_obj(x)
%       x            - Current point vector (n x 1)
%       d            - Search direction vector (n x 1)
%       g            - Current gradient vector at x (n x 1)
%       alpha0       - Initial step length (default: 1.0)
%       rho          - Contraction factor in (0, 1) (default: 0.5)
%       c1           - Armijo condition parameter in (0, 1) (default: 1e-4)
%       max_ls_iters - Maximum line search iterations allowed (default: 50)
%
%   Outputs:
%       alpha        - Accepted step length satisfying Armijo condition
%       x_new        - Updated point vector: x + alpha * d
%       f_new        - Objective function value at x_new
%       g_new        - Gradient vector at x_new
%       ls_iters     - Number of line search iterations executed
%
% Armijo Condition:
%   f(x + alpha * d) <= f(x) + c1 * alpha * (g' * d)

% Set default parameters if not provided
if nargin < 5 || isempty(alpha0),       alpha0 = 1.0; end
if nargin < 6 || isempty(rho),          rho = 0.5; end
if nargin < 7 || isempty(c1),           c1 = 1e-4; end
if nargin < 8 || isempty(max_ls_iters), max_ls_iters = 50; end

% Directional derivative: slope = g^T * d
slope = g' * d;

% Safeguard: check if d is a valid descent direction
if slope >= 0
    warning('backtracking_armijo: Not a descent direction (g^T * d >= 0).');
end

% Evaluate current objective function value
f_cur = f_obj(x);

% Initialize step size and iteration counter
alpha = alpha0;
ls_iters = 0;

% Candidate new point
x_new = x + alpha * d;
f_new = f_obj(x_new);

% Backtracking loop: decrease alpha until Armijo condition holds
while f_new > f_cur + c1 * alpha * slope && ls_iters < max_ls_iters
    alpha = rho * alpha;
    x_new = x + alpha * d;
    f_new = f_obj(x_new);
    ls_iters = ls_iters + 1;
end

% Optional: compute gradient at new point if requested
if nargout > 3
    [~, g_new] = f_obj(x_new);
end
end