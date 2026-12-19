% Quick error test
n = 10;
x0 = ones(n, 1);

mode = 'central';

% Test f_nondiag
[f1, g1, H1] = f_nondiag(x0);
[g1_num, H1_num] = finite_diff(@f_nondiag, x0, 1e-6, mode, false);

fprintf('Nondiag Grad Error: %.2e\n', norm(g1 - g1_num));
fprintf('Nondiag Hess Error: %.2e\n', norm(full(H1 - H1_num), 'fro'));

% Test f_diag
p = 2;
[f2, g2, H2] = f_diag(x0, p);
[g2_num, H2_num] = finite_diff(@(x) f_diag(x, p), x0, 1e-6, mode, true);

fprintf('Diag Grad Error:    %.2e\n', norm(g2 - g2_num));
fprintf('Diag Hess Error:    %.2e\n', norm(full(H2 - H2_num), 'fro'));