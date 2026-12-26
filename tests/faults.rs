use ternary_entropy::*;

fn d(a: f64, b: f64, c: f64) -> TernaryDistribution {
    TernaryDistribution::new(a, b, c).unwrap()
}

#[test]
fn kl_and_cross_entropy_are_infinite_when_q_misses_an_outcome() {
    let (p, q) = (d(0.5, 0.5, 0.0), d(1.0, 0.0, 0.0));
    assert_eq!(kl_divergence(&p, &q), f64::INFINITY);
    assert_eq!(cross_entropy(&p, &q), f64::INFINITY);
}

#[test]
fn nan_is_not_a_probability() {
    assert!(TernaryDistribution::new(f64::NAN, 0.5, 0.5).is_none());
    let mut m = [[0.0; 3]; 3];
    m[0] = [f64::NAN, 0.5, 0.5];
    assert!(JointDistribution::new(m).is_none());
}

#[test]
fn a_tiny_q_gives_a_large_finite_divergence() {
    let q = d(1.0, f64::from_bits(1), 0.0);
    let p = d(0.5, 0.5, 0.0);
    assert!((kl_divergence(&p, &q) - 536.0).abs() < 1e-9);
    assert!(js_divergence(&d(1.0, 0.0, 0.0), &q).abs() < 1e-12);
}

/// Every distribution with twelfths as probabilities.
fn grid() -> Vec<[f64; 3]> {
    let mut v = Vec::new();
    for a in 0..=12 {
        for b in 0..=12 - a {
            v.push([a, b, 12 - a - b].map(|x| x as f64 / 12.0));
        }
    }
    v
}

#[test]
fn divergences_match_the_definitions_on_a_grid() {
    let kl = |p: &[f64; 3], q: &[f64; 3]| -> f64 {
        (0..3)
            .filter(|&i| p[i] > 0.0)
            .map(|i| p[i] * (p[i] / q[i]).log2())
            .sum()
    };
    let close = |x: f64, y: f64| x == y || (x - y).abs() < 1e-9;
    for p in grid() {
        for q in grid() {
            let (a, b) = (d(p[0], p[1], p[2]), d(q[0], q[1], q[2]));
            let got = kl_divergence(&a, &b);
            assert!(got >= 0.0 && close(got, kl(&p, &q)), "{p:?} {q:?} {got}");
            let h = shannon_entropy(&a);
            assert!(close(cross_entropy(&a, &b), h + kl(&p, &q)), "{p:?} {q:?}");
            let m = [0, 1, 2].map(|i| (p[i] + q[i]) / 2.0);
            let js = js_divergence(&a, &b);
            assert!(
                close(js, (kl(&p, &m) + kl(&q, &m)) / 2.0) && (0.0..=1.0 + 1e-12).contains(&js)
            );
        }
    }
}

#[test]
fn mutual_information_matches_the_definition() {
    let t = Ternary::all();
    let mut x = 1u64;
    for _ in 0..3000 {
        let mut pairs = Vec::new();
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        for _ in 0..1 + (x >> 40) % 8 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            pairs.push((t[(x >> 33) as usize % 3], t[(x >> 50) as usize % 3]));
        }
        let j = JointDistribution::from_pairs(&pairs);
        let (a, b) = (j.marginal_first(), j.marginal_second());
        let mut want = 0.0;
        for u in t {
            for v in t {
                let p = j.joint_prob(u, v);
                if p > 0.0 {
                    want += p * (p / (a.prob(u) * b.prob(v))).log2();
                }
            }
        }
        let got = mutual_information(&j);
        assert!(got >= 0.0 && (got - want).abs() < 1e-9, "{pairs:?}");
        assert!((conditional_entropy(&j) - (shannon_entropy(&b) - got)).abs() < 1e-9);
    }
}
