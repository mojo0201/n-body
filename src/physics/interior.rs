//! A deliberately simple composition diagnostic for planets.
//!
//! This is not a thermodynamic interior model: it reads the mass, bulk
//! density and taxonomic class the spawner already produced and turns them
//! into an illustrative iron / silicate / ice / gas split. It never changes a
//! radius, density or saved state.

use super::*;

/// Fractional composition of a planet, with the fractions summing to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetInterior {
    pub iron: f64,
    pub silicate: f64,
    pub ice: f64,
    pub gas: f64,
    /// Approximate iron-core radius as a fraction of the planet radius.
    pub core_radius_fraction: f64,
}

/// Composition of planet `i`, or `None` for a non-planet or degenerate state.
///
/// A gas giant is mostly hydrogen/helium; an icy world keeps a large ice
/// fraction; a rocky world's iron fraction rises with its bulk density. The
/// numbers are deliberately coarse, and every fraction is finite and in
/// `0..=1`.
pub fn planet_interior(b: &Bodies, i: usize) -> Option<PlanetInterior> {
    if !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
        return None;
    }
    let m = b.m[i];
    let rho = b.bulk_density[i];
    if !(m > 0.0) || !m.is_finite() || !(rho > 0.0) || !rho.is_finite() {
        return None;
    }
    let (iron, ice, gas) = if m >= 50.0 {
        // Jupiter is ~85–90 % H/He by mass, and the envelope fraction keeps
        // rising slowly with mass; 0.45 (the old value) described a
        // predominantly heavy-element giant.
        let envelope = (0.70 + 0.08 * (m / 50.0).log10()).clamp(0.55, 0.97);
        (0.0, if rho < 1.5 { 0.03 } else { 0.0 }, envelope)
    } else if b.class[i] == BodyClass::Icy {
        let ice = if rho < 1.3 { 0.62 } else { 0.42 };
        (0.03, ice, 0.0)
    } else {
        let iron = ((rho - 3.0) / 4.0).clamp(0.02, 0.65);
        let ice = if rho < 1.5 { 0.12 } else { 0.0 };
        (iron, ice, 0.0)
    };
    let silicate = (1.0 - iron - ice - gas).max(0.0);
    let sum = iron + silicate + ice + gas;
    let core = if iron > 0.0 {
        (0.55 * (iron / 0.32).cbrt()).clamp(0.05, 0.9)
    } else {
        0.0
    };
    Some(PlanetInterior {
        iron: iron / sum,
        silicate: silicate / sum,
        ice: ice / sum,
        gas: gas / sum,
        core_radius_fraction: core,
    })
}
