# Changelog

## 0.1.2

- `kl_divergence` and `cross_entropy` return `f64::INFINITY` when Q is zero where P is not. They skipped the term, so KL could be negative (-0.5) and cross-entropy 0.
- `TernaryDistribution::new` and `JointDistribution::new` reject NaN.
- A very small Q no longer overflows to infinity in `kl_divergence`.
