//! Barnes–Hut octree for O(n log n) gravity.
//!
//! Bodies are bucketed into octants until each cell holds a single body
//! (a leaf) or shrinks below `MIN_NODE_SIZE` (a collapsed leaf). Every
//! internal node stores the total mass and center of mass of its subtree,
//! letting a distant cluster be treated as a single point mass.

use super::*;

/// Cells smaller than this are treated as coincident: further subdivision
/// would not separate bodies, so they collapse into one high-multiplicity leaf.
pub(super) const MIN_NODE_SIZE: f64 = 1e-9;

/// Gravitational source mass of body `i`.
///
/// Every force path must read the same column: `fill_grav_mass` scales rubble
/// tracers (`ImpactDebris` / `TidalDebris`) by `RUBBLE_GRAV_FRAC`, and the
/// direct kernels use that column (`forces.rs`). The tree used to read `m`, so
/// a resolved disk's self-gravity was 1/`RUBBLE_GRAV_FRAC` = 1000× stronger the
/// moment a scene crossed `BH_THRESHOLD`, and the same bodies' trajectories
/// depended on the total body count. Falls back to `m` when the column has not
/// been filled for this body set (a hand-built `Bodies` in a test).
#[inline]
fn gmass(b: &Bodies, i: usize) -> f64 {
    b.grav_mass.get(i).copied().unwrap_or(b.m[i])
}

/// One octree cell. `body` encodes the node kind:
///   `>= 0` — leaf holding a single body index,
///   `-1`   — internal node with children,
///   `-2`   — collapsed leaf of coincident bodies (treated as one mass).
///
/// Exactly one cache line: `repr(align(64))` makes every node in
/// `Tree::nodes` start on a line, and the record holds everything the walk
/// reads for a node it visits (mass, centre of mass, cell size, a leaf's
/// velocity and index, the pre-order skip), so a visit is one line and never
/// touches the body columns. The old 104-byte record spanned two lines.
///
/// The cell centre is not stored; only the build needs it, and the recursion
/// already carries it. The walk does not read `Tree::children` either: an
/// opened node's first child is the next node in the arena.
#[repr(C, align(64))]
pub(super) struct Node {
    pub(super) com_x: f64,
    pub(super) com_y: f64,
    pub(super) com_z: f64,
    pub(super) m: f64,
    /// Internal or collapsed node: the cell half-width. Single-body leaf: the
    /// body's `vx` (a leaf is always accepted, so it never needs a size).
    pub(super) size: f64,
    /// Single-body leaf: the body's `vy`, `vz`. Unused otherwise.
    pub(super) lvy: f64,
    pub(super) lvz: f64,
    pub(super) body: i32,
    /// Index of the first node after this node's subtree (pre-order skip).
    pub(super) next: u32,
}

// Every visit reads one node: keep it to one cache line.
const _: () = assert!(std::mem::size_of::<Node>() == 64);

impl Node {
    pub(super) fn empty() -> Self {
        Self {
            com_x: 0.0,
            com_y: 0.0,
            com_z: 0.0,
            m: 0.0,
            size: 0.0,
            lvy: 0.0,
            lvz: 0.0,
            body: -1,
            next: 0,
        }
    }
}

/// Flat arena of all nodes. Index 0 is the root after `build` returns.
pub struct Tree {
    pub(super) nodes: Vec<Node>,
    /// Child node indices of `nodes[k]`, or `-1` when absent; index-aligned
    /// with `nodes`. The walk does not read them (it follows the pre-order
    /// layout and `Node::next`); they record the tree's shape by octant.
    /// Octant `q` is high-x if bit 0 is set, high-y if bit 1, high-z if bit
    /// 2, so the first four are the old quadtree's order, at low z.
    pub(super) children: Vec<[i32; 8]>,
    /// Reused build scratch: the body indices in octant-partition order. Kept
    /// on the tree so `rebuild` allocates nothing in the steady state.
    idx: Vec<u32>,
}

impl Tree {
    /// Build the full tree. The root cell is a cube covering the body
    /// bounding box with margin, so all bodies fall strictly inside.
    pub fn build(b: &Bodies) -> Self {
        let mut tree = Tree {
            nodes: Vec::new(),
            children: Vec::new(),
            idx: Vec::new(),
        };
        tree.rebuild(b);
        tree
    }

    /// Rebuild `self` from `b`, reusing the node arena and the index buffer.
    ///
    /// The block stepper rebuilds once per block, on the final sub-tick (the
    /// only one a cold body walks it on), so at n ≥ `BH_THRESHOLD` this saves
    /// two multi-hundred-kilobyte allocations per base step. The result is
    /// identical to `Tree::build`: same octant order, same node indices, same
    /// moments, so every force derived from it is unchanged.
    pub fn rebuild(&mut self, b: &Bodies) {
        let n = b.len();
        self.nodes.clear();
        self.children.clear();
        self.idx.clear();
        if n == 0 {
            return;
        }
        let (mut xmin, mut xmax, mut ymin, mut ymax) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        let (mut zmin, mut zmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..n {
            // Non-finite coordinates stay out of the root box: an infinite one
            // would make the root size infinite, and `fill_subtree` only
            // terminates because the cell size halves towards `MIN_NODE_SIZE`.
            // Such a body still lands in a leaf (its comparisons send it to one
            // side), and its NaN forces reach every body as in the direct sum.
            let (x, y, z) = (b.x[i], b.y[i], b.z[i]);
            if x.is_finite() {
                xmin = xmin.min(x);
                xmax = xmax.max(x);
            }
            if y.is_finite() {
                ymin = ymin.min(y);
                ymax = ymax.max(y);
            }
            if z.is_finite() {
                zmin = zmin.min(z);
                zmax = zmax.max(z);
            }
        }
        // Halve before adding or subtracting so no sum can overflow (bodies
        // near ±f64::MAX). Halving a normal number is exact, so for any box
        // that neither overflows nor has subnormal bounds these equal
        // `(min + max) * 0.5` and `max(extent) * 0.5` bit for bit.
        let cx = xmin * 0.5 + xmax * 0.5;
        let cy = ymin * 0.5 + ymax * 0.5;
        let cz = zmin * 0.5 + zmax * 0.5;
        let size = (xmax * 0.5 - xmin * 0.5)
            .max(ymax * 0.5 - ymin * 0.5)
            .max(zmax * 0.5 - zmin * 0.5)
            .max(0.5)
            + 1.0;
        self.idx.extend(0..n as u32);
        // Flat arena in pre-order: the root is index 0 and every node's subtree
        // follows it contiguously, children in descending octant order, so
        // `Node::next` (the end of the subtree) is all the walk needs. One
        // arena for the whole tree (a binary-octree over n bodies has at most
        // 2n - 1 nodes; a chain of single-child cells grows it, which `Vec`
        // handles), no per-octant `Vec`, and no index-fixup pass — a child's
        // slot is reserved before it is filled, so its index is known up front.
        // `reserve` keeps the previous block's capacity when it is larger.
        self.nodes.reserve(2 * n - 1);
        self.children.reserve(2 * n - 1);
        self.nodes.push(Node::empty());
        self.children.push([-1; 8]);
        let Tree {
            nodes,
            children,
            idx,
        } = self;
        fill_subtree(b, idx, cx, cy, cz, size, 0, nodes, children);
    }
}

/// Unstable partition of `idx` so that all elements satisfying `pred` come
/// first. Returns the split point. Works in place with a single pass.
pub(super) fn partition_in_place(idx: &mut [u32], mut pred: impl FnMut(u32) -> bool) -> usize {
    let mut lo = 0;
    let mut hi = idx.len();
    while lo < hi {
        if pred(idx[lo]) {
            lo += 1;
        } else {
            hi -= 1;
            idx.swap(lo, hi);
        }
    }
    lo
}

impl Tree {
    /// Acceleration on body `i` plus a suggested timestep limit.
    ///
    /// Walks the tree in arena (pre-order) order without a stack, accepting a
    /// node either as a distant cluster (opened by the `theta` criterion) or
    /// a single-body leaf. The returned timestep limit is the tightest of the
    /// local dynamical time and the pair crossing time over all accepted
    /// nodes. The tree is a snapshot (leaves carry their body's position and
    /// velocity), so walk it only at the positions it was built from.
    #[inline]
    pub(super) fn accel_for(&self, b: &Bodies, i: usize) -> (f64, f64, f64, f64) {
        self.accel_for_lim::<true>(b, i)
    }

    /// `accel_for` with the step-size limiter optional at compile time.
    ///
    /// `LIMITER = false` stops the walk from reading the target body's mass
    /// and velocity and returns `f64::INFINITY` instead of a limit (a
    /// sentinel — see `force_direct_on_lim`). The acceleration is
    /// bit-identical: the limiter only observes values the force term already
    /// computes.
    #[inline]
    pub(super) fn accel_for_lim<const LIMITER: bool>(
        &self,
        b: &Bodies,
        i: usize,
    ) -> (f64, f64, f64, f64) {
        let xi = b.x[i];
        let yi = b.y[i];
        let zi = b.z[i];
        // Source mass and velocity for the step limiter: the same columns the
        // direct kernels use. Dead when `LIMITER` is false.
        let mi = gmass(b, i);
        let vxi = b.vx[i];
        let vyi = b.vy[i];
        let vzi = b.vz[i];
        let theta2 = BH_THETA * BH_THETA;
        let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);

        // Running maxima of 1/t_dyn²/G and v²/d² over accepted nodes;
        // converted to a timestep by `dt_limit` at the end.
        let mut s_max = 0.0f64;
        let mut w_max = 0.0f64;

        // Stackless pre-order walk: an opened node's first child is the next
        // node in the arena, and `next` skips a node's whole subtree. Children
        // are laid out in descending octant order, the order the old explicit
        // stack popped them, so the force sums reduce in the same order.
        let nodes = &self.nodes[..];
        let mut k = 0usize;
        while k < nodes.len() {
            let n = &nodes[k];
            // Massless nodes (bodies, or whole subtrees, with zero source mass)
            // neither cost traversal nor feed (m_i + 0)/d³ into the limiter.
            if n.m == 0.0 {
                k = n.next as usize;
                continue;
            }
            // A single-body leaf stores its body's position as its COM.
            let dx = n.com_x - xi;
            let dy = n.com_y - yi;
            let dz = n.com_z - zi;
            let d2 = dx * dx + dy * dy + dz * dz + SOFT2;

            let leaf = n.body >= 0;
            if leaf {
                if n.body as usize == i {
                    k = n.next as usize;
                    continue;
                }
            } else if n.body == -2 {
                if d2 < 4.0 * SOFT2 {
                    k = n.next as usize;
                    continue;
                }
            } else if !(n.size * n.size < theta2 * d2) {
                // `size` is the cell *half*-width, so acceptance is the
                // textbook `edge / d < 2·BH_THETA = 0.5`; `d2` carries the
                // softening, so a cell under `BH_THETA·ε` (25 km) is always
                // accepted. Open: the first child follows its parent.
                k += 1;
                continue;
            }

            let inv_d2 = 1.0 / d2;
            let inv = inv_d2 * inv_d2.sqrt();
            let f = G * n.m * inv;
            sx += f * dx;
            sy += f * dy;
            sz += f * dz;

            if LIMITER {
                // 1/t_dyn² / G = (mi + mj) / d³
                let s = (mi + n.m) * inv;
                if s > s_max {
                    s_max = s;
                }
                if leaf {
                    // The leaf carries its body's velocity (`size` is vx).
                    let dvx = n.size - vxi;
                    let dvy = n.lvy - vyi;
                    let dvz = n.lvz - vzi;
                    // v² / d²
                    let w = (dvx * dvx + dvy * dvy + dvz * dvz) * inv_d2;
                    if w > w_max {
                        w_max = w;
                    }
                }
            }
            k = n.next as usize;
        }
        let dt = if LIMITER {
            dt_limit(s_max, w_max)
        } else {
            f64::INFINITY
        };
        (sx, sy, sz, dt)
    }
}

/// Fill `nodes[slot]` with the subtree over `indices`, appending descendants to
/// the arena. The slot itself is reserved by the caller before this runs, so a
/// parent can store its children's indices without a fix-up pass.
///
/// Moments are aggregated bottom-up from the child roots in octant order — the
/// same reduction order the previous per-octant `Vec<Node>` build used — so the
/// resulting `com_*`, and every force derived from them, are bit-identical.
fn fill_subtree(
    b: &Bodies,
    indices: &mut [u32],
    cx: f64,
    cy: f64,
    cz: f64,
    size: f64,
    slot: usize,
    nodes: &mut Vec<Node>,
    child_slots: &mut Vec<[i32; 8]>,
) {
    let n_here = indices.len();
    debug_assert!(n_here > 0, "empty octants are never given a slot");
    // Single body: leaf.
    if n_here == 1 {
        nodes[slot] = single_body_leaf(b, indices[0] as usize, cx, cy, cz);
        nodes[slot].next = nodes.len() as u32;
        return;
    }
    // Coincident bodies below the resolution limit: collapse into one
    // leaf carrying the group's aggregate mass and center of mass.
    if size < MIN_NODE_SIZE {
        nodes[slot] = collapsed_leaf(b, indices, cx, cy, cz, size);
        nodes[slot].next = nodes.len() as u32;
        return;
    }

    let h = size * 0.5;
    let mut kids = [-1i32; 8];
    // Children go into the arena in *descending* octant order: the stackless
    // walk visits them in arena order, which is the order the old explicit
    // stack popped them (highest octant first), so every force sum keeps its
    // summation order. Each octant's slice is independent, so the leaf
    // contents and the moments below are unchanged.
    for (q, sl) in split_into_octants(b, indices, cx, cy, cz)
        .into_iter()
        .enumerate()
        .rev()
    {
        // Empty octant: no node. The parent keeps its child slot at -1.
        if sl.is_empty() {
            continue;
        }
        let child = nodes.len();
        // Reserve the slot *before* recursing: `child` is what the parent
        // stores, and it stays valid however much the arena grows below. The
        // two arenas are index-aligned, so both get a slot here.
        nodes.push(Node::empty());
        child_slots.push([-1; 8]);
        kids[q] = child as i32;
        let qx = if q & 1 == 0 { cx - h } else { cx + h };
        let qy = if q & 2 == 0 { cy - h } else { cy + h };
        let qz = if q & 4 == 0 { cz - h } else { cz + h };
        fill_subtree(b, sl, qx, qy, qz, h, child, nodes, child_slots);
    }

    // Cell moments from the child roots, in octant order.
    let mut total_m = 0.0;
    let mut com_x = 0.0;
    let mut com_y = 0.0;
    let mut com_z = 0.0;
    for c in kids {
        if c < 0 {
            continue;
        }
        let child = &nodes[c as usize];
        total_m += child.m;
        com_x += child.m * child.com_x;
        com_y += child.m * child.com_y;
        com_z += child.m * child.com_z;
    }
    let (com_x, com_y, com_z) = if total_m > 0.0 {
        (com_x / total_m, com_y / total_m, com_z / total_m)
    } else {
        // A massless cell falls back to its own centre.
        (cx, cy, cz)
    };
    nodes[slot] = Node {
        size,
        m: total_m,
        com_x,
        com_y,
        com_z,
        lvy: 0.0,
        lvz: 0.0,
        body: -1,
        next: nodes.len() as u32,
    };
    child_slots[slot] = kids;
}

/// A leaf holding exactly one body (centre of the cell if it is massless).
///
/// The mass is the gravitational source mass (`gmass`), not the inertial one,
/// so a leaf and an internal node feed the same value to the force sum.
fn single_body_leaf(b: &Bodies, i: usize, cx: f64, cy: f64, cz: f64) -> Node {
    let m = gmass(b, i);
    let (com_x, com_y, com_z) = if m > 0.0 {
        (b.x[i], b.y[i], b.z[i])
    } else {
        (cx, cy, cz)
    };
    Node {
        // A leaf is always accepted, so its size slot carries vx instead.
        size: b.vx[i],
        m,
        com_x,
        com_y,
        com_z,
        lvy: b.vy[i],
        lvz: b.vz[i],
        body: i as i32,
        next: 0,
    }
}

/// A leaf standing for several bodies too close to separate (`body == -2`).
///
/// Mass and centre of mass must come from the same column, or the node would
/// weight positions by inertial mass while contributing a different total mass.
fn collapsed_leaf(b: &Bodies, indices: &[u32], cx: f64, cy: f64, cz: f64, size: f64) -> Node {
    let mut total_m = 0.0;
    let mut com_x = 0.0;
    let mut com_y = 0.0;
    let mut com_z = 0.0;
    for &i in indices {
        let i = i as usize;
        let mi = gmass(b, i);
        total_m += mi;
        com_x += mi * b.x[i];
        com_y += mi * b.y[i];
        com_z += mi * b.z[i];
    }
    let (com_x, com_y, com_z) = if total_m > 0.0 {
        (com_x / total_m, com_y / total_m, com_z / total_m)
    } else {
        (cx, cy, cz)
    };
    Node {
        size,
        m: total_m,
        com_x,
        com_y,
        com_z,
        lvy: 0.0,
        lvz: 0.0,
        body: -2,
        next: 0,
    }
}

/// Split the slice into eight octants by partitioning z, then y within each
/// half, then x within each quarter. O(n_here) per level, allocation-free.
/// Octant order is `x | y << 1 | z << 2`.
fn split_into_octants<'a>(
    b: &Bodies,
    indices: &'a mut [u32],
    cx: f64,
    cy: f64,
    cz: f64,
) -> [&'a mut [u32]; 8] {
    let nz = partition_in_place(indices, |i| b.z[i as usize] < cz);
    let (zlo, zhi) = indices.split_at_mut(nz);
    let [a0, a1, a2, a3] = split_into_quadrants(b, zlo, cx, cy);
    let [b0, b1, b2, b3] = split_into_quadrants(b, zhi, cx, cy);
    [a0, a1, a2, a3, b0, b1, b2, b3]
}

/// Split one full-z facing into four quadrants: y first, then x.
fn split_into_quadrants<'a>(
    b: &Bodies,
    indices: &'a mut [u32],
    cx: f64,
    cy: f64,
) -> [&'a mut [u32]; 4] {
    let ny = partition_in_place(indices, |i| b.y[i as usize] < cy);
    let (ylo, yhi) = indices.split_at_mut(ny);
    let [p0, p1] = split_into_pairs(b, ylo, cx);
    let [p2, p3] = split_into_pairs(b, yhi, cx);
    [p0, p1, p2, p3]
}

/// Split one edge into its two octants along x.
fn split_into_pairs<'a>(b: &Bodies, indices: &'a mut [u32], cx: f64) -> [&'a mut [u32]; 2] {
    let nx = partition_in_place(indices, |i| b.x[i as usize] < cx);
    let (xlo, xhi) = indices.split_at_mut(nx);
    [xlo, xhi]
}

/// Combine the largest `1/t_dyn²/G` and `v²/d²` seen into a step limit.
#[inline]
pub(super) fn dt_limit(s_max: f64, w_max: f64) -> f64 {
    let t_dyn = (1.0 / (G * s_max)).sqrt();
    let t_vel = (1.0 / w_max).sqrt();
    (ETA_GRAV * t_dyn).min(ETA_VEL * t_vel)
}
