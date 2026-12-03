import numpy as np


def difference_in_means(x, y):
    return np.mean(x) - np.mean(y)


def permutation_null(x, y, n_perm, seed=0):
    # TODO: pooled sample; one rng.permutation per round; first len(x) vs the rest; array of differences
    # set seed
    rng = np.random.default_rng(seed)

    # length of x
    n_x = len(x)

    # pooled sample
    pooled = np.concatenate((x, y))

    # shuffle
    shuffled_diffs = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(pooled)
        shuffled_diffs[i] = difference_in_means(shuffled[:n_x], shuffled[n_x:])

    return shuffled_diffs


def permutation_pvalue(x, y, n_perm, seed=0):
    # TODO: fraction of |null| >= |observed|, rounded to 4 decimals
    # compute permutation statistics
    observed_diff = difference_in_means(x, y)
    null_diffs = permutation_null(x, y, n_perm, seed=seed)

    # compute fraction of |null| >= |observed|
    pvalue = np.sum(np.abs(null_diffs) >= np.abs(observed_diff)) / n_perm
    return pvalue


def permutation_test(x, y, n_perm, alpha, seed=0):
    # TODO: (observed, pvalue, reject)
    observed = difference_in_means(x, y)
    pvalue = permutation_pvalue(x, y, n_perm, seed=seed)
    reject = pvalue < alpha
    return observed, pvalue, reject
