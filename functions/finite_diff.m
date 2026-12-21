function [f, g, H] = finite_diff(x, problem, h, grad_mode, p)
% FINITE_DIFF Value, gradient and Hessian with structured finite differences.
%
%   [f, g, H] = finite_diff(x, problem, h, grad_mode, p)
%
%   x         - Column vector n x 1
%   problem   - 'nondiag' (Problem 78) or 'diag' (parametrized Problem 16)
%   h         - Finite difference step (centered differences)
%   grad_mode - 'exact': exact gradient, approximated Hessian
%               'fd'   : approximated gradient and Hessian
%   p         - Parameter of the diagonal problem (default: 5)
%
% The value f is always exact. The outputs match what the solvers expect.

if nargin < 5 || isempty(p), p = 5; end
n = length(x);

switch problem
    case 'nondiag'
        f_exact = @f_nondiag;
        g_fd    = @(z) grad_fd_nondiag(z, h);
        r = 2;      % pentadiagonal Hessian
    case 'diag'
        f_exact = @(z) f_diag(z, p);
        g_fd    = @(z) grad_fd_diag(z, h, p);
        r = 0;      % diagonal Hessian
    otherwise
        error('finite_diff: unknown problem "%s".', problem);
end

f = f_exact(x);
if nargout < 2, return; end

switch grad_mode
    case 'exact'
        grad = @(z) exact_grad(f_exact, z);
    case 'fd'
        grad = g_fd;
    otherwise
        error('finite_diff: unknown grad_mode "%s".', grad_mode);
end

g = grad(x);
if nargout < 3, return; end

% Hessian: centered differences of the gradient. Columns farther apart
% than 2r do not share nonzero rows, so they are perturbed together:
% 2r+1 groups ("colors"), independently of n.
m = 2*r + 1;
I = []; J = []; V = [];
for c = 1:min(m, n)
    j = (c:m:n)';
    e = zeros(n, 1);
    e(j) = 1;
    dg = (grad(x + h*e) - grad(x - h*e)) / (2*h);
    for off = -r:r
        i = j + off;
        ok = i >= 1 & i <= n;
        I = [I; i(ok)];
        J = [J; j(ok)];
        V = [V; dg(i(ok))];
    end
end
H = sparse(I, J, V, n, n);
H = (H + H') / 2;   % enforce symmetry
end

function g = exact_grad(f_exact, x)
[~, g] = f_exact(x);
end

function g = grad_fd_nondiag(x, h)
% Centered difference of f, restricted to the three residuals that depend on
% x_j. The difference of squares is expanded to avoid cancellation.
n = length(x);
t = exp(x) / (n + 1)^2;
v = [0; x(1:n-1)] - 2*x + [x(2:n); 0] - t;

d_plus  = -2*h - t * expm1(h);     % change of v_j for x_j + h
d_minus =  2*h - t * expm1(-h);    % change of v_j for x_j - h

g = [0; v(1:n-1)] + [v(2:n); 0] ...
    + (d_plus - d_minus) .* (2*v + d_plus + d_minus) / (4*h);
end

function g = grad_fd_diag(x, h, p)
% Centered difference of the single term depending on x_k, simplified with
% trigonometric identities to avoid cancellation.
n = length(x);
k = (1:n)';
gamma = 1 + 0.5 * (p ./ (9 + k.^2)) .* (1 + 0.2 * (-1).^(p + k));
C = 2 * gamma;
C(n) = -(n - 1) * gamma(n);
g = (k .* sin(x) + C .* cos(x)) * (sin(h) / h);
end