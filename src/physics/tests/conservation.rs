//! Tests: conservation invariants (L, p, mass) across merges.

use super::super::*;
use super::shared::*;

// ===========================================================================
// a — merge conservation
// ===========================================================================
#[test]
fn a_merge_conserves_angular_momentum() {
    let mut b = pair(1.0, 0.3, 0.4, 0.6);
    shift(&mut b, 40.0, -25.0, 3.0, 2.0);
    b.spin[0] = 0.01;
    b.spin[1] = -0.004;
    let s0 = snapshot(&b);
    assert!(s0.0.abs() > 1e-3, "test needs a non-zero L");
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_eq!(b.stats.merges, 1);
    assert_conserved(s0, &b);
}

#[test]
fn a_star_merge_conserves_angular_momentum() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(0.5, 0.2, -3.0, 40.0, 1.0, BodyKind::Planet);
    let s0 = snapshot(&b);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_conserved(s0, &b);
}

#[test]
fn a_debris_conserves_everything() {
    let mut b = pair(1.0, 0.107, 1.0, 0.7);
    shift(&mut b, -30.0, 12.0, 1.5, -0.7);
    let s0 = snapshot(&b);
    collision_pass(&mut b, DT, None);
    assert!(b.len() > 3, "expected fragments, got {} bodies", b.len());
    assert_conserved(s0, &b);
}

/// The block stepper's allocations are pooled on `Bodies`: after a completed
/// step the tree and index lists come back, and the next step reuses their
/// capacity instead of allocating a tree and three population-sized buffers.
#[test]
fn block_scratch_is_returned_and_reused() {
    let mut b = Bodies::with_capacity(420);
    // 420 bodies is below YOSHIDA_MAX_N but n²·3 > YOSHIDA_WORK_MAX, so the
    // block stepper is selected. They are far apart and at rest, keeping the
    // step quiet (kmax = 0) and inside CULL_DIST.
    for k in 0..420 {
        b.push(100.0 * k as f64, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    assert!(
        b.blk.by_rung.is_empty(),
        "a fresh Bodies must not carry block scratch"
    );
    advance(&mut b, DT);
    assert!(
        !b.blk.by_rung.is_empty() && !b.blk.rung_dt.is_empty(),
        "the block scratch was not returned to the bodies"
    );
    assert!(b.blk.bucket_pos.capacity() >= b.len());
    let (by_rung_cap, active_cap, bucket_cap) = (
        b.blk.by_rung.capacity(),
        b.blk.active.capacity(),
        b.blk.bucket_pos.capacity(),
    );
    advance(&mut b, DT);
    assert_eq!(
        b.blk.by_rung.capacity(),
        by_rung_cap,
        "the rung-list buffer was reallocated"
    );
    assert_eq!(
        b.blk.active.capacity(),
        active_cap,
        "the active buffer was reallocated"
    );
    assert_eq!(
        b.blk.bucket_pos.capacity(),
        bucket_cap,
        "the bucket buffer was reallocated"
    );
}
