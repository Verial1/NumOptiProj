function [g_approx, H_approx] = finite_diff(f_handle, x, h, mode, is_diag)
% FINITE_DIFF Approximates gradient and Hessian using finite differences.
%
%   [g_approx, H_approx] = finite_diff(f_handle, x, h, mode, is_diag)
%
%   Inputs:
%       f_handle - Function handle returning [f, g] or f
%       x        - Point at which to evaluate derivatives (n x 1)
%       h        - Step size (e.g., 1e-5 for central diff, 1e-7 for forward)
%       mode     - 'central' (default) or 'forward'
%       is_diag  - Boolean, true if Hessian is known to be diagonal (default: false)
%
%   Outputs:
%       g_approx - Approximated gradient vector (n x 1)
%       H_approx - Approximated Hessian matrix (n x n, sparse if is_diag=true)

    % Default params
    if nargin < 3 || isempty(h),       h = 1e-6; end
    if nargin < 4 || isempty(mode),    mode = 'central'; end
    if nargin < 5 || isempty(is_diag), is_diag = false; end

    n = length(x);
    g_approx = zeros(n, 1);

    % 1. Gradient Approximation
    if strcmp(mode, 'central')
        for i = 1:n
            e_i = zeros(n, 1); 
            e_i(i) = 1;
            f_plus  = f_handle(x + h * e_i);
            f_minus = f_handle(x - h * e_i);
            g_approx(i) = (f_plus - f_minus) / (2 * h);
        end
    else % Forward difference, costs almost half compared to central finite difference
        f_0 = f_handle(x);
        for i = 1:n
            e_i = zeros(n, 1); e_i(i) = 1;
            f_plus = f_handle(x + h * e_i);
            g_approx(i) = (f_plus - f_0) / h;
        end
    end

    % 2. Hessian Approximation (if requested)
    if nargout > 1
        if is_diag
            % Exploiting diagonal structure: only compute H_ii
            H_diag = zeros(n, 1);
            f_0 = f_handle(x);
            for i = 1:n
                e_i = zeros(n, 1); e_i(i) = 1;
                f_plus  = f_handle(x + h * e_i);
                f_minus = f_handle(x - h * e_i);
                H_diag(i) = (f_plus - 2*f_0 + f_minus) / (h^2);
            end
            H_approx = spdiags(H_diag, 0, n, n);
        else
            % General case: full/sparse Hessian via gradient differences if handle provides grad
            % If f_handle returns [f, g], we use gradient central differences
            [~, g_0] = f_handle(x);
            H_approx = zeros(n, n);
            for j = 1:n
                e_j = zeros(n, 1); e_j(j) = 1;
                [~, g_plus]  = f_handle(x + h * e_j);
                [~, g_minus] = f_handle(x - h * e_j);
                H_approx(:, j) = (g_plus - g_minus) / (2 * h);
            end
            H_approx = sparse(0.5 * (H_approx + H_approx')); % Symmetrize
        end
    end
end
