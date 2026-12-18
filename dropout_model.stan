 data {
  int<lower=1> N;                   // Number of students
  int<lower=1> K;                   // Number of predictors
  array[N] int<lower=1, upper=5> Y; // Ordinal dropout intention (1 = never ... 5 = always)
  matrix[N, K] X;                   // Design matrix (without intercept)
  real<lower=0> prior_sd_beta;      // Prior SD for beta (e.g., 0.5, 1.0, 2.5)
  int<lower=0, upper=1> prior_only; // 1 = Prior Predictive Check, 0 = Full Posterior
}

parameters {
  vector[K] beta;                   // Regression coefficients (log-odds scale)
  ordered[4] c;                     // 4 cutpoints for 5 ordered categories
}

model {
  // Priors
  beta ~ normal(0, prior_sd_beta);
  c ~ student_t(3, 0, 2.5);

  // Likelihood (skipped during prior predictive check)
  if (prior_only == 0) {
    Y ~ ordered_logistic(X * beta, c);
  }
}

generated quantities {
  vector[N] log_lik;                // Pointwise log-likelihood for LOO-CV
  array[N] int y_rep;               // Predictive replications
  vector[N] eta = X * beta;         // Linear predictor

  for (n in 1:N) {
    log_lik[n] = ordered_logistic_lpmf(Y[n] | eta[n], c);
    y_rep[n]   = ordered_logistic_rng(eta[n], c);
  }
}