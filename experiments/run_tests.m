addpath(genpath(pwd));

n  = 1000;
x0 = ones(n, 1);
fd = @(x) f_diag(x, 5);

% Problem 78
[x1, f1, s1] = modified_newton(@f_nondiag, x0);
[x2, f2, s2] = nonlinear_conj_grad(@f_nondiag, x0, struct('method', 'PR'));

% Funzione diagonale
[x3, f3, s3] = modified_newton(fd, x0);
[x4, f4, s4] = nonlinear_conj_grad(fd, x0, struct('method', 'FR'));

s1, s2, s3, s4