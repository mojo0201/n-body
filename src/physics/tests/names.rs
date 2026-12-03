//! Systematic names: the planet-letter sequence that follows a host star.

use super::super::names::planet_letter;

/// The IAU sequence: b..z for the first 25 planets, then the two-letter
/// continuation aa, ab.. (rather than bb, which is where the first cut landed).
#[test]
fn planet_letter_follows_the_iau_sequence() {
    for (k, want) in [
        (0, "b"),
        (1, "c"),
        (24, "z"),
        (25, "aa"),
        (26, "ab"),
        (49, "ay"),
        (50, "az"),
        (51, "ba"),
        (52, "bb"),
        (76, "bz"),
        (77, "ca"),
    ] {
        assert_eq!(planet_letter(k), want, "planet {k}");
    }
}

/// Distinct and alphabetic across a much wider range than any spawn produces,
/// so two planets of one host can never collide on a name. 25 single letters plus
/// 26² two-letter ones is 701 names before the sequence has to wrap.
#[test]
fn planet_letters_are_distinct_and_lowercase() {
    let mut seen = std::collections::HashSet::new();
    for k in 0..701 {
        let s = planet_letter(k);
        assert!(
            s.chars().all(|c| c.is_ascii_lowercase()),
            "{k} -> {s:?} is not plain lowercase"
        );
        assert!(
            seen.insert(s.clone()),
            "{k} -> {s:?} repeats an earlier letter"
        );
    }
    assert_eq!(seen.len(), 701);
}
