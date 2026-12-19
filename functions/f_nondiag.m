function [f, g, H] = f_nondiag(x) 
    % NONDIAG Computes value, gradient, and sparse Hessian for Problem 78.
    %
    % [f, g, H] = nondiag(x) 
    % Input: 
    %   x - Column vector of size n x 1 
    %
    % Outputs: 
    %   f - Objective function scalar value 
    %   g - Gradient column vector of size n x 1 
    %   H - Sparse Hessian matrix of size n x n
    %
    % Problem 78, p. 20 (22): 
    % f(x) = 0.5 * sum_{i=1}^n (x_{i-1} - 2*x_i + x_{i+1} - exp(x_i)/(n+1)^2)^2 
    % with: x_0 = x_{n+1} = 0. 
    
    n = length(x); 
    exp_x = exp(x); 
    denom = (n + 1)^2; 
    term_exp = exp_x / denom; 
    
    % Boundary conditions x_0 = x_{n+1} = 0 
    x_prev = [0; x(1:n-1)];     % vector shifted one place to the right, with starting 0
    x_next = [x(2:n); 0];       % vector shifted one place to the left, with ending 0
    
    % Auxiliary vector v_i for i = 1:n 
    v = x_prev - 2*x + x_next - term_exp;
    
    % Objective function evaluation 
    f = 0.5 * sum(v.^2); 
    
    % Compute gradient if requested 
    if nargout > 1  % how many output arguments have we asked when calling this function? if 1 (only f) nargout is 1, if 2 ([f, g] = nondiag(x)) we get 2, etc 
        % Jacobian matrix J of vector v(x): tridiagonal symmetric matrix because in our function we only have x_{i-1}, x_i and x_{i+1}
        % J_ii = -2 - exp(x_i)/(n+1)^2  Diagonal
        % J_{i, i+1} = 1    First upper diagonal
        % J_{i, i-1} = 1    First lower diagonal
        d_main = -2 - term_exp; 
        d_sub = ones(n-1, 1); 
        d_sup = ones(n-1, 1); 
    
        % Build sparse tridiagonal Jacobian 
        J = spdiags([[d_sub; 0], d_main, [0; d_sup]], [-1, 0, 1], n, n); 
    
        % Gradient: g = J^T * v = J * v (since J is symmetric) 
        g = J * v; 
    end 
    
    % Compute Hessian if requested 
    if nargout > 2 
        % Hessian H = J^T * J + D 
        % D is a diagonal matrix with D_ii = -v_i * exp(x_i) / (n+1)^2 
        D_diag = -v .* term_exp;
        D = spdiags(D_diag, 0, n, n); 
        % Pentadiagonal sparse Hessian 
        H = J * J + D; 
    end 
end