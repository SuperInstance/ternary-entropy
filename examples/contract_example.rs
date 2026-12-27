// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use ternary_entropy::{max_entropy, shannon_entropy, Ternary, TernaryDistribution};
    let seq = [Ternary::Positive, Ternary::Positive, Ternary::Negative, Ternary::Neutral, Ternary::Positive];
    let dist = TernaryDistribution::from_sequence(&seq);
    assert_eq!(dist.probs(), &[0.6, 0.2, 0.2]);
    assert!((shannon_entropy(&dist) - 1.370951).abs() < 1e-6 && max_entropy() > 1.58);
}
