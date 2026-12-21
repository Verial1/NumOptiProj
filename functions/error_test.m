% Compare finite differences with exact derivatives
n  = 1000;
x0 = ones(n, 1);
p  = 5;

for problem = {'nondiag', 'diag'}
    if strcmp(problem{1}, 'nondiag')
        [~, g, H] = f_nondiag(x0);
    else
        [~, g, H] = f_diag(x0, p);
    end
    for h = [1e-4, 1e-8, 1e-12]
        for mode = {'exact', 'fd'}
            [~, g_fd, H_fd] = finite_diff(x0, problem{1}, h, mode{1}, p);
            fprintf('%-7s h=%.0e %-5s  grad err: %.2e  Hess err: %.2e\n', ...
                problem{1}, h, mode{1}, ...
                norm(g - g_fd) / norm(g), norm(H - H_fd, 'fro') / norm(H, 'fro'));
        end
    end
end