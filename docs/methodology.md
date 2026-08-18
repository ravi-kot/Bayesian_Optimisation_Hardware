# Methodology Notes

We optimize an unknown bounded objective observed with additive Gaussian noise. Every method receives the same fixed evaluation budget.

## Gaussian-process surrogate

A Gaussian Process Regressor with a Matern-5/2 kernel models the objective from accumulated observations. Its posterior supplies both predictive mean and uncertainty.

## Expected Improvement

For maximization, EI combines the predicted improvement over the incumbent with posterior uncertainty. It therefore assigns value both to promising and insufficiently explored candidates.

## Upper Confidence Bound

`UCB(x) = mean(x) + beta * std(x)`. The mean term exploits currently promising regions; the uncertainty term explores poorly characterized regions.

## Candidate selection

Each acquisition policy is evaluated over a large scrambled Sobol candidate set. This keeps selection inspectable rather than hiding it behind another optimizer.

## Evaluation

Hartmann-6 has a known optimum, so quality is measured using simple regret on the noise-free objective values of sampled points. The optimizer only sees noisy observations; noise-free values are used solely for offline evaluation.
