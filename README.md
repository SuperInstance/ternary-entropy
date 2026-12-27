# ternary-entropy — how settled is a three-valued signal?

**Thesis.** A stream of `+1 / 0 / −1` decisions — buy/hold/sell,
agree/neutral/disagree, accelerate/coast/brake — has a measurable
amount of surprise in it, and that amount is not a vibe: it is Shannon
entropy over a three-outcome alphabet, bounded by log₂(3) ≈ 1.585
bits. This crate is that measurement, plus the standard companions
(conditional entropy, mutual information, KL and Jensen–Shannon
divergence, cross-entropy, sliding-window traces, a first-order
entropy-rate estimate), with zero dependencies and
`#![forbid(unsafe_code)]`.

## Why — the question, and the negative space

The question: *is this signal actually deciding anything, and does
knowing one signal tell me about another?* Binary entropy tools force
you to collapse the neutral outcome into one of the poles, which
throws away exactly the state ternary systems exist to represent —
the abstention, the hold, the "not yet".

What this crate is **not**: it does not estimate distributions with
smoothing or priors (plug-in frequencies only — see Limitations), it
does not do Bayesian inference over ternary variables
(`ternary-bayesian`), compression (`ternary-compression`,
`entropy-codec`), or general-alphabet information theory
(`entropy-estimators`, `harmonic-entropy`). Its `Ternary` enum is its
own; it does not import `ternary-core`/`ternary-types` — map values
at the seam.

## Theory, stated properly

For a distribution `P = (p₊, p₋, p₀)` over {Positive, Negative,
Neutral}:

- **Entropy** `H(P) = −Σ p·log₂ p` bits, with the convention
  `0·log 0 = 0`. Range: 0 (deterministic) to log₂(3) ≈ 1.584963
  (uniform). `normalized_entropy = H / log₂(3)` rescales to [0, 1].
- **Joint / conditional / mutual information.** For paired variables
  with 3×3 joint table: `H(A,B)` is entropy of the table as a
  9-outcome distribution; `H(B|A) = Σₐ P(a)·H(B|A=a)`;
  `I(A;B) = H(A) + H(B) − H(A,B) ≥ 0`, zero iff independent (up to
  floating-point rounding — the code does not clamp `I` at zero, so
  a value like −1e−17 on independent data is rounding, not signal).
- **KL divergence** `D(P‖Q) = Σ p·log₂(p/q)` bits: asymmetric,
  `≥ 0`, zero iff `P = Q`, and `+∞` when `P` puts mass where `Q`
  has none. The code computes it as `Σ p·(log₂p − log₂q)` (a
  difference of logs, so a tiny `q` cannot overflow a ratio) and
  clamps tiny negative rounding residue to 0.
- **Cross-entropy** `H(P,Q) = −Σ p·log₂ q = H(P) + D(P‖Q)`, likewise
  `+∞` on unsupported mass.
- **Jensen–Shannon divergence**
  `JS(P,Q) = ½D(P‖M) + ½D(Q‖M)`, `M = (P+Q)/2`: symmetric, always
  finite (M is positive wherever P or Q is), bounded by 1 bit
  regardless of alphabet size.
- **Entropy rate, honestly labelled.** `entropy_rate(seq)` is
  `H(Xₜ | Xₜ₋₁)` estimated from consecutive pairs — the first-order
  Markov estimate of per-symbol uncertainty. The true entropy rate
  of a process is a limit over longer contexts; this is the
  one-step approximation, useful for "is the sequence settling?"
  and not a proof about the generating process. Sequences shorter
  than 2 return 0.0.
- **Sliding entropy** recomputes plug-in entropy per window:
  O(n·w) time, one value per window position, empty result when
  `window_size == 0` or exceeds the sequence length.

### Worked example, with numbers

Sequence `+, +, −, 0, +` gives counts (3, 1, 1), so
`P = (0.6, 0.2, 0.2)`:

- `H = −[0.6·log₂0.6 + 0.2·log₂0.2 + 0.2·log₂0.2] = 1.370951` bits
- normalized: `1.370951 / 1.584963 = 0.864974`
- `D(P‖uniform) = log₂3 − H = 0.214012` bits (identity worth
  knowing: divergence from uniform is exactly the entropy deficit)
- sliding windows of 3 — `(+,+,−)`, `(+,−,0)`, `(−,0,+)` — have
  entropies `0.918296`, `1.584963`, `1.584963`: the trace shows the
  signal going from leaning-positive to maximally unsettled.

These numbers are asserted in the doctest below, not just printed.

## Install and use

```toml
[dependencies]
ternary-entropy = "0.1"
```

Every `rust` block in this README is a doctest
(`#[doc = include_str!("../README.md")]`):

```rust
use ternary_entropy::*;

let seq = vec![
    Ternary::Positive, Ternary::Positive, Ternary::Negative,
    Ternary::Neutral, Ternary::Positive,
];
let dist = TernaryDistribution::from_sequence(&seq);
assert_eq!(dist.probs(), &[0.6, 0.2, 0.2]);

let h = shannon_entropy(&dist);
assert!((h - 1.370951).abs() < 1e-6, "H = {h}");
assert!((max_entropy() - 1.584963).abs() < 1e-6);
assert!((normalized_entropy(&dist) - 0.864974).abs() < 1e-6);

let uniform = TernaryDistribution::uniform();
assert!((kl_divergence(&dist, &uniform) - 0.214012).abs() < 1e-6);
// Cross-entropy splits as H(P) + D(P||Q).
assert!((cross_entropy(&dist, &uniform) - (h + 0.214012)).abs() < 1e-6);
// JS is symmetric and bounded by 1 bit.
assert!((js_divergence(&dist, &uniform) - js_divergence(&uniform, &dist)).abs() < 1e-12);
assert!(js_divergence(&dist, &uniform) <= 1.0);

let trace = sliding_entropy(&seq, 3);
assert_eq!(trace.len(), 3);
assert!((trace[0] - 0.918296).abs() < 1e-6);
assert!((trace[1] - max_entropy()).abs() < 1e-12);

// Constructors refuse invalid distributions instead of normalizing silently.
assert!(TernaryDistribution::new(0.5, 0.5, 0.5).is_none()); // sums to 1.5
assert!(TernaryDistribution::new(0.6, 0.2, 0.2).is_some());
```

## API guide

| Item | Meaning |
|---|---|
| `Ternary::{Positive, Negative, Neutral}` | The outcome; `value()` → `1 / −1 / 0`, `all()` → the three |
| `TernaryDistribution::new(p₊, p₋, p₀) -> Option<_>` | `None` unless finite, non-negative, sums to 1 within 1e−10 |
| `::uniform()`, `::from_sequence(&[Ternary])` | Uniform; plug-in frequencies (empty sequence → uniform) |
| `prob(t)`, `probs() -> &[f64; 3]`, `is_valid()` | Accessors; order is `[Positive, Negative, Neutral]` |
| `shannon_entropy`, `max_entropy`, `normalized_entropy` | H in bits; log₂3; H/log₂3 |
| `JointDistribution::from_pairs`, `::new([[f64;3];3]) -> Option<_>` | 3×3 table `[first][second]`; empty pairs → all-zero table (guard yourself) |
| `marginal_first/second`, `joint_prob`, `conditional_prob` | Marginals and `P(B\|A)` (0.0 when `P(A) = 0`) |
| `joint_entropy`, `conditional_entropy`, `mutual_information` | H(A,B); H(B\|A); I(A;B) |
| `kl_divergence`, `cross_entropy`, `js_divergence` | Bits; KL/cross `+∞` on unsupported mass; JS finite, ≤ 1 |
| `sliding_entropy(seq, w)`, `entropy_rate(seq)` | Window trace; first-order H(Xₜ\|Xₜ₋₁) estimate |

Complexity: distribution measures are O(1) (three outcomes);
`from_sequence`/`from_pairs` are O(n); `sliding_entropy` is O(n·w).

## Honest limitations

- **Plug-in estimates only.** No Laplace/add-α smoothing, no
  bias correction (plug-in entropy is biased low on small samples),
  no confidence intervals. Sparse data ⇒ zeros in Q ⇒ infinite KL /
  cross-entropy, by design and documented, but you must smooth
  upstream if that is not what you want.
- **Empty-input conventions differ by type**: empty sequence →
  uniform distribution; empty pairs → all-zero joint table whose
  marginals are invalid. Both are documented in rustdoc; neither
  panics.
- **`entropy_rate` is first-order only** (see Theory). Longer-memory
  structure is invisible to it.
- **Floating point**: validity tolerance 1e−10; probabilities below
  ~1e−15 lose precision in logs. `mutual_information` is not clamped
  at zero.
- No streaming/incremental updates; sliding windows recompute.

## Near-miss routing — if this is not quite it

| You actually need… | Go to |
|---|---|
| Entropy of arbitrary alphabets / estimators with bias correction | `entropy-estimators` |
| Entropy as a coding budget (Huffman/LZ choice) | `entropy-codec`, `harmonic-entropy` |
| Bayesian inference over ternary variables | `ternary-bayesian` |
| Compressing ternary sequences | `ternary-compression` |
| The trit type itself, logic, agreement | `ternary-core`, `ternary-types` |
| Is this sequence predictable / peek-proof monitoring | `e-process`, `seqe-guard` |

## What also goes with

- `ternary-core` / `ternary-types` — produce the trits; this crate
  measures their settledness (map `True→Positive`, `False→Negative`,
  `Neutral/Unknown→Neutral` at the seam).
- `deadband-filter` — gate a continuous signal into ternary events,
  then watch `sliding_entropy` for regime change.
- `conservation-core` — pair an entropy trace with a conservation
  audit when a pipeline must account for both information and mass.

## Help improve this

Well-scoped, welcome contributions: add-α smoothing as an explicit
opt-in constructor, Miller–Madow or jackknife bias correction with
the estimator named in the API, an O(n) incremental sliding window,
clamping/documenting `mutual_information` rounding, and unifying the
empty-input conventions. If a number in this README ever disagrees
with the code, file it with the smallest sequence that shows it —
the doctest above is the contract.

## References

- Shannon, C. E. "A Mathematical Theory of Communication,"
  *Bell System Technical Journal*, 1948 — entropy, conditional
  entropy, entropy rate.
- Cover, T. M. & Thomas, J. A. *Elements of Information Theory*,
  2nd ed., Wiley, 2006 — KL/JS divergence, mutual information,
  plug-in estimation pitfalls.
- Lin, J. "Divergence Measures Based on the Shannon Entropy,"
  *IEEE Trans. Information Theory*, 1991 — Jensen–Shannon.

## License

MIT
