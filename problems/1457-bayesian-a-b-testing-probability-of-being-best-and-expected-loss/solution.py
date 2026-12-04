from math import lgamma, exp, log


def posterior_params(successes, trials, alpha_prior=1.0, beta_prior=1.0):
    # TODO: (alpha_prior + successes, beta_prior + trials - successes)
    alpha_posterior = alpha_prior + successes
    beta_posterior = beta_prior + trials - successes
    return float(alpha_posterior), float(beta_posterior)

def lincbeta(x, y):
    return lgamma(x) + lgamma(y) - lgamma(x + y)

def prob_b_beats_a(a_A, b_A, a_B, b_B):
    log_beta_terms = [lincbeta(a_A + i, b_A + b_B) - log(b_B + i) - lincbeta(1 + i, b_B) - lincbeta(a_A, b_A) for i in range(int(round(a_B, 0)))]
    beta_terms = [exp(lx) for lx in log_beta_terms]
    return sum(beta_terms)

def expectation_prob(a, b):
    return a / (a + b)

def expected_loss(a_A, b_A, a_B, b_B):
    # Compute expectation values for each rate
    expectation_p_A = expectation_prob(a_A, b_A)
    expectation_p_B = expectation_prob(a_B, b_B)
    
    # Compute the expected loss for each
    loss_B = expectation_p_A * (1 - prob_b_beats_a(a_A + 1, b_A, a_B, b_B)) - expectation_p_B * (1 - prob_b_beats_a(a_A, b_A, a_B + 1, b_B))
    loss_A = expectation_p_B * prob_b_beats_a(a_A, b_A, a_B + 1, b_B) - expectation_p_A * prob_b_beats_a(a_A + 1, b_A, a_B, b_B)

    return loss_A, loss_B


def decide(a_A, b_A, a_B, b_B, threshold):
    loss_A, loss_B = expected_loss(a_A, b_A, a_B, b_B)
    if loss_A < threshold and loss_A < loss_B:
        return 'A'
    elif loss_B < threshold and loss_B < loss_A:
        return 'B'
    else:
        return 'continue'
