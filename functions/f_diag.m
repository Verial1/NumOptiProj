function [f, g, H] = f_diag(x, p)
% DIAG Computes value, gradient, and diagonal Hessian for Problem 16 (parametrized).
%
%   [f, g, H] = diag(x, p)
%
%   Inputs:
%       x - Column vector of size n x 1
%       p - Scalar parameter
%
%   Outputs:
%       f - Objective function scalar value
%       g - Gradient column vector of size n x 1
%       H - Sparse diagonal Hessian matrix of size n x n (or vector if needed)
%
% Tailored Parametrization of Problem 16, p. 5 (7):
%   f(x) = sum_{i=1}^n i * ( (1 - cos(x_i)) + gamma_{i-1}(p)*sin(x_{i-1}) - gamma_{i+1}(p)*sin(x_{i+1}) )
%   with boundary conditions x_0 = x_{n+1} = 0 and gamma_0(p) = gamma_{n+1}(p) = 1.

    if nargin < 2   % if number of input argument <2, default to p = 5
        p = 5; % Default parameter value if not specified
    end
    
    n = length(x);
    i_vec = (1:n)'; % Column vector of indices 1 to n

    % Compute gamma_i(p) for all i, 1:n. Vectorized
    gamma = 1 + 0.5 * (p ./ (9 + i_vec.^2)) .* (1 + 0.2 * ((-1).^(p + i_vec)));

    % Compute coefficients C_k multiplying sin(x_k) for each variable x_k:
    % For 1 <= k < n: C_k = (k+1)*gamma_k - (k-1)*gamma_k = 2 * gamma_k
    % For k = n:     C_n = -(n-1)*gamma_n
    C = zeros(n, 1);
    if n > 1
        C(1:n-1) = 2 * gamma(1:n-1);
        C(n)     = -(n - 1) * gamma(n);
    else
        C(1) = 0;
    end

    % Objective function evaluation
    f = sum(i_vec .* (1 - cos(x)) + C .* sin(x));

    % Compute gradient if requested
    if nargout > 1
        g = i_vec .* sin(x) + C .* cos(x);
    end

    % Compute Hessian if requested (diagonal matrix)
    % Since each term depends only on x_i, all mixed derivatives (i!=j) will be equal to 0, so its a diagonal Hessian
    if nargout > 2
        H_diag = i_vec .* cos(x) - C .* sin(x);
        H = spdiags(H_diag, 0, n, n); % Returns sparse diagonal matrix
    end
end