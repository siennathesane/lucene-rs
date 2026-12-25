//! HNSW vector index for approximate nearest-neighbor search, ported 1:1 from Lucene's
//! `org.apache.lucene.util.hnsw` (10.6.1).
//!
//! The graph build uses geometric level assignment, beam-search candidate collection, the
//! diversity heuristic on link selection, and diversity-checked eviction of the
//! least-diverse neighbor when a full node receives an incoming link.
//!
//! Per the project's format rule the on-disk layout is our own (`.vec`); neighbor scores
//! exist only during construction and are not serialized.
// Numeric kernel ported 1:1 from Lucene: the hot scoring loop and integer casts mirror the
// Java source, so the numeric lints are relaxed here (and only here).
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    // the threshold exploration compares exact next-up floats, like Lucene's
    // `shouldExploreMinSim`
    clippy::float_cmp,
    // Lucene's score formulas are `(1 + similarity) / 2`; keep the exact arithmetic
    clippy::manual_midpoint
)]

use crate::document::VectorSim;

/// Maximum connections per node on upper layers (Lucene's `DEFAULT_MAX_CONN`); layer 0
/// allows twice this.
pub(crate) const DEFAULT_M: u32 = 16;
/// Size of the candidate queue maintained while searching during construction
/// (Lucene's `DEFAULT_BEAM_WIDTH`).
pub(crate) const DEFAULT_BEAM_WIDTH: u32 = 100;
const NO_ENTRY: u32 = u32::MAX;

/// One graph edge: neighbor node ordinal plus the similarity between the two endpoint
/// vectors (needed for the diversity heuristic during construction only).
type Edge = (u32, f32);

/// A dense f32 vector field with its HNSW graph: flat row-major vectors plus per-layer
/// adjacency.
pub struct VectorField {
    pub(crate) dim: usize,
    pub(crate) sim: VectorSim,
    pub(crate) vectors: Vec<f32>,
    /// Per level (ascending), per node ordinal: the neighbor list. Level 0 holds every
    /// node; nodes not present on a level have an empty list.
    pub(crate) levels: Vec<Vec<Vec<Edge>>>,
    pub(crate) entry: u32,
}

impl VectorField {
    /// Number of indexed vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vectors.len() / self.dim.max(1)
    }

    /// The dimension of the indexed vectors.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The stored vector of document ordinal `ord`.
    #[must_use]
    pub fn vector(&self, ord: usize) -> &[f32] {
        let at = ord * self.dim;
        &self.vectors[at..at + self.dim]
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Approximate nearest neighbors of `query`: up to `k` node ordinals with similarity
    /// scores, descending (Lucene's per-segment `KnnFloatVectorQuery` search at `k`
    /// candidates).
    #[must_use]
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut results = TopKCollector::new(k);
        if self.levels.is_empty() || self.entry == NO_ENTRY {
            // graph-less field (below Lucene's tiny-segment threshold): scan the
            // flat vectors exhaustively
            let dim = self.dim.max(1);
            for (ord, v) in self.vectors.chunks(dim).enumerate() {
                let score = self.sim.score(query, v);
                results.collect(u32::try_from(ord).unwrap_or(u32::MAX), score);
            }
            return results.into_vec();
        }
        let count = self.levels[0].len();
        let mut visited = VisitedSet::new(count);
        let ctx = SearchCtx {
            vectors: &self.vectors,
            dim: self.dim,
            sim: self.sim,
            query,
            levels: &self.levels,
        };
        let eps = if self.levels.len() > 1 {
            find_best_entry_point(&ctx, self.levels.len(), self.entry, &mut visited)
        } else {
            [self.entry]
        };
        let mut candidates = UnboundedCandidates::new();
        search_level(&ctx, 0, &eps, &mut results, &mut candidates, &mut visited);
        results.into_vec()
    }
}

/// The similarity score of a query against a stored vector (Lucene's
/// `VectorSimilarityFunction.floatVectorScore`).
impl VectorSim {
    #[must_use]
    pub fn score(self, query: &[f32], v: &[f32]) -> f32 {
        match self {
            Self::Euclidean => {
                let mut sq = 0.0f32;
                for i in 0..query.len().min(v.len()) {
                    let d = query[i] - v[i];
                    sq = d.mul_add(d, sq);
                }
                1.0 / (1.0 + sq.sqrt())
            }
            Self::DotProduct => (1.0 + dot(query, v)) / 2.0,
            Self::Cosine => {
                let mut d = 0.0f32;
                let mut nq = 0.0f32;
                let mut nv = 0.0f32;
                for i in 0..query.len().min(v.len()) {
                    d = query[i].mul_add(v[i], d);
                    nq = query[i].mul_add(query[i], nq);
                    nv = v[i].mul_add(v[i], nv);
                }
                let cos = d / ((nq * nv).sqrt() + f32::EPSILON);
                (1.0 + cos) / 2.0
            }
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        acc = a[i].mul_add(b[i], acc);
    }
    acc
}

fn us(node: u32) -> usize {
    usize::try_from(node).unwrap_or(usize::MAX)
}

/// Visited-node bit set.
struct VisitedSet {
    bits: Vec<u64>,
}

impl VisitedSet {
    fn new(capacity: usize) -> Self {
        Self {
            bits: vec![0u64; capacity.div_ceil(64)],
        }
    }

    fn get_and_set(&mut self, node: u32) -> bool {
        let (word, bit) = (us(node) / 64, us(node) % 64);
        let mask = 1u64 << bit;
        let had = self.bits[word] & mask != 0;
        self.bits[word] |= mask;
        had
    }

    fn clear(&mut self) {
        self.bits.fill(0);
    }
}

/// Bounded top-k collector: min-heap by score keeping the k best (Lucene's
/// `TopKnnCollector`).
struct TopKCollector {
    heap: Vec<(f32, u32)>,
    k: usize,
}

impl TopKCollector {
    fn new(k: usize) -> Self {
        Self {
            heap: Vec::new(),
            k: k.max(1),
        }
    }

    /// The worst score kept; candidates below it cannot make the result set.
    fn min_competitive_similarity(&self) -> f32 {
        if self.heap.len() >= self.k {
            self.heap.first().map_or(f32::NEG_INFINITY, |h| h.0)
        } else {
            f32::NEG_INFINITY
        }
    }

    /// Inserts a result; `true` when it entered the top-k (the threshold may move).
    fn collect(&mut self, node: u32, score: f32) -> bool {
        if self.heap.len() < self.k {
            self.push(score, node);
            return true;
        }
        match self.heap.first() {
            Some(&(worst, worst_node))
                if score > worst || (score == worst && node < worst_node) =>
            {
                self.heap[0] = (score, node);
                self.sift_down(0);
                true
            }
            _ => false,
        }
    }

    /// Less competitive than `b` (lower score; on ties the higher node id loses,
    /// so equal-score ties keep the lowest document, like Lucene's `ScoreDoc`).
    fn worse(a: (f32, u32), b: (f32, u32)) -> bool {
        a.0 < b.0 || (a.0 == b.0 && a.1 > b.1)
    }

    fn push(&mut self, score: f32, node: u32) {
        self.heap.push((score, node));
        let mut i = self.heap.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !Self::worse(self.heap[i], self.heap[parent]) {
                break;
            }
            self.heap.swap(parent, i);
            i = parent;
        }
    }

    fn sift_down(&mut self, mut i: usize) {
        loop {
            let (l, r) = (i * 2 + 1, i * 2 + 2);
            let mut smallest = i;
            if l < self.heap.len() && Self::worse(self.heap[l], self.heap[smallest]) {
                smallest = l;
            }
            if r < self.heap.len() && Self::worse(self.heap[r], self.heap[smallest]) {
                smallest = r;
            }
            if smallest == i {
                return;
            }
            self.heap.swap(smallest, i);
            i = smallest;
        }
    }

    /// Results sorted by descending score.
    fn into_vec(mut self) -> Vec<(u32, f32)> {
        self.heap
            .sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.heap.into_iter().map(|(s, n)| (n, s)).collect()
    }
}

/// Unbounded max-heap of beam candidates; `pop` returns the best (highest score), like
/// Lucene's search-time `NeighborQueue`.
struct UnboundedCandidates {
    heap: Vec<(f32, u32)>,
}

impl UnboundedCandidates {
    const fn new() -> Self {
        Self { heap: Vec::new() }
    }

    fn clear(&mut self) {
        self.heap.clear();
    }

    fn add(&mut self, node: u32, score: f32) {
        self.heap.push((score, node));
        let mut i = self.heap.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.heap[parent].0 >= self.heap[i].0 {
                break;
            }
            self.heap.swap(parent, i);
            i = parent;
        }
    }

    const fn size(&self) -> usize {
        self.heap.len()
    }

    fn top_score(&self) -> f32 {
        self.heap.first().map_or(f32::NEG_INFINITY, |h| h.0)
    }

    fn pop(&mut self) -> u32 {
        let last = self.heap.len() - 1;
        self.heap.swap(0, last);
        let (_, node) = self.heap.pop().unwrap_or((f32::NEG_INFINITY, NO_ENTRY));
        let mut i = 0;
        loop {
            let (l, r) = (i * 2 + 1, i * 2 + 2);
            let mut largest = i;
            if l < self.heap.len() && self.heap[l].0 > self.heap[largest].0 {
                largest = l;
            }
            if r < self.heap.len() && self.heap[r].0 > self.heap[largest].0 {
                largest = r;
            }
            if largest == i {
                break;
            }
            self.heap.swap(largest, i);
            i = largest;
        }
        node
    }
}

/// Everything the graph searches need: stored vectors, their shape, and the graph
/// itself.
struct SearchCtx<'a> {
    vectors: &'a [f32],
    dim: usize,
    sim: VectorSim,
    query: &'a [f32],
    levels: &'a [Vec<Vec<Edge>>],
}

impl SearchCtx<'_> {
    fn score(&self, ord: u32) -> f32 {
        let at = us(ord) * self.dim;
        self.sim.score(self.query, &self.vectors[at..at + self.dim])
    }

    fn neighbors(&self, level: usize, node: u32) -> &[Edge] {
        self.levels
            .get(level)
            .and_then(|l| l.get(us(node)))
            .map_or(&[], Vec::as_slice)
    }
}

/// The beam search over one layer (Lucene's `HnswGraphSearcher.searchLevel`): repeatedly
/// expand the best remaining candidate while it can still produce results, feeding newly
/// scored nodes into both the candidate queue and the top-k results.
fn search_level(
    ctx: &SearchCtx,
    level: usize,
    eps: &[u32],
    results: &mut TopKCollector,
    candidates: &mut UnboundedCandidates,
    visited: &mut VisitedSet,
) {
    candidates.clear();
    visited.clear(); // each level search starts from a fresh visited set (Lucene's
    // `prepareScratchState`)
    let mut min_accepted = results.min_competitive_similarity().next_up();
    let mut should_explore_min_sim = true;
    for &ep in eps {
        if visited.get_and_set(ep) {
            continue;
        }
        let score = ctx.score(ep);
        candidates.add(ep, score);
        results.collect(ep, score);
        min_accepted = results.min_competitive_similarity().next_up();
    }
    while candidates.size() > 0 {
        let top = candidates.top_score();
        if top < min_accepted {
            // explore one candidate at the exact threshold, then stop (Lucene's
            // `shouldExploreMinSim`)
            if should_explore_min_sim && top.next_up() == min_accepted {
                should_explore_min_sim = false;
            } else {
                break;
            }
        }
        let node = candidates.pop();
        for &(friend, _) in ctx.neighbors(level, node) {
            if visited.get_and_set(friend) {
                continue;
            }
            let score = ctx.score(friend);
            if score >= min_accepted {
                candidates.add(friend, score);
                if results.collect(friend, score) {
                    let old = min_accepted;
                    min_accepted = results.min_competitive_similarity().next_up();
                    if min_accepted > old {
                        should_explore_min_sim = true;
                    }
                }
            }
        }
    }
}

/// Greedy descent through the upper layers to the best layer-0 entry point (Lucene's
/// `findBestEntryPoint`).
fn find_best_entry_point(
    ctx: &SearchCtx,
    num_levels: usize,
    entry: u32,
    visited: &mut VisitedSet,
) -> [u32; 1] {
    let mut current = entry;
    if current == NO_ENTRY || num_levels == 1 {
        return [current];
    }
    let mut current_score = ctx.score(current);
    for level in (1..num_levels).rev() {
        let mut found_better = true;
        visited.get_and_set(current);
        while found_better {
            found_better = false;
            for &(friend, _) in ctx.neighbors(level, current) {
                if visited.get_and_set(friend) {
                    continue;
                }
                let score = ctx.score(friend);
                if score > current_score {
                    current_score = score;
                    current = friend;
                    found_better = true;
                }
            }
        }
    }
    [current]
}

/// `SplitMix64` deterministic level assignment (the project's stand-in for Lucene's
/// `SplittableRandom` — same geometric distribution, a different bit stream).
struct LevelRandom {
    state: u64,
}

impl LevelRandom {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        f64::from_bits((z >> 11) | 0x3FF0_0000_0000_0000) - 1.0
    }
}

/// Per-node neighbor list with a descending-score sorted prefix (Lucene's
/// `NeighborArray`).
struct NeighborArray {
    nodes: Vec<u32>,
    scores: Vec<f32>,
    sorted: usize,
    max: usize,
    /// Scores sorted descending when set; the build-time scratch arrays are ascending so
    /// the selection loop can walk best-first from the end (Lucene's `scoresDescOrder`).
    desc: bool,
}

/// Scoring context for one base vector: every candidate score is that candidate's
/// similarity to `base` (Lucene's `scorer.setScoringOrdinal(base)`).
struct ScoreCtx<'a> {
    vectors: &'a [f32],
    dim: usize,
    sim: VectorSim,
    base: &'a [f32],
}

impl ScoreCtx<'_> {
    fn score(&self, ord: usize) -> f32 {
        let at = ord * self.dim;
        self.sim.score(self.base, &self.vectors[at..at + self.dim])
    }
}

impl NeighborArray {
    const fn new(max: usize) -> Self {
        Self {
            nodes: Vec::new(),
            scores: Vec::new(),
            sorted: 0,
            max,
            desc: true,
        }
    }

    /// An ascending-order scratch array (build-time candidates).
    const fn new_ascending(max: usize) -> Self {
        Self {
            nodes: Vec::new(),
            scores: Vec::new(),
            sorted: 0,
            max,
            desc: false,
        }
    }

    const fn size(&self) -> usize {
        self.nodes.len()
    }

    fn add_in_order(&mut self, node: u32, score: f32) {
        let ordered = self.scores.last().is_none_or(|&prev| {
            if self.desc {
                prev >= score
            } else {
                prev <= score
            }
        });
        debug_assert!(ordered, "added out of order");
        self.nodes.push(node);
        self.scores.push(score);
        self.sorted += 1;
    }

    fn add_out_of_order(&mut self, node: u32, score: f32) {
        self.nodes.push(node);
        self.scores.push(score);
    }

    /// Sorts unsorted tail entries into the descending prefix; returns the sorted indexes
    /// of the formerly-unchecked entries ascending (Lucene's `NeighborArray.sort`).
    fn sort_unchecked(&mut self, ctx: &ScoreCtx) -> Vec<usize> {
        let mut unchecked: Vec<usize> = Vec::new();
        while self.sorted < self.nodes.len() {
            let idx = self.sorted;
            let node = self.nodes[idx];
            let mut score = self.scores[idx];
            if score.is_nan() {
                score = ctx.score(us(node));
                self.scores[idx] = score;
            }
            // right-most insertion point within the descending prefix
            let mut lo = 0usize;
            let mut hi = self.sorted;
            while lo < hi {
                let mid = usize::midpoint(lo, hi);
                if self.scores[mid] > score {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            // move the entry from `idx` into `lo` (shift, like Lucene's arraycopy)
            let (n, s) = (self.nodes.remove(idx), self.scores.remove(idx));
            self.nodes.insert(lo, n);
            self.scores.insert(lo, s);
            for u in &mut unchecked {
                if *u >= lo {
                    *u += 1;
                }
            }
            unchecked.push(lo);
            self.sorted += 1;
        }
        unchecked.sort_unstable();
        unchecked
    }

    /// The index of the least-diverse neighbor, searched from the most distant end
    /// (Lucene's `findWorstNonDiverse`). Each candidate is scored through itself
    /// (`setScoringOrdinal(nodes.get(i))`): it is non-diverse when some other array
    /// element is at least as close to it as it is to the owner.
    fn find_worst_non_diverse(
        &mut self,
        owner_ctx: &ScoreCtx,
        vectors: &[f32],
        dim: usize,
        sim: VectorSim,
    ) -> usize {
        let unchecked = self.sort_unchecked(owner_ctx);
        let mut cursor: Option<usize> = Some(unchecked.len().saturating_sub(1));
        for i in (1..self.nodes.len()).rev() {
            let Some(c) = cursor else {
                break;
            };
            if self.is_worst_non_diverse(i, &unchecked, c, vectors, dim, sim) {
                return i;
            }
            if i == unchecked[c] {
                cursor = c.checked_sub(1);
            }
        }
        self.nodes.len() - 1
    }

    fn is_worst_non_diverse(
        &self,
        candidate: usize,
        unchecked: &[usize],
        cursor: usize,
        vectors: &[f32],
        dim: usize,
        sim: VectorSim,
    ) -> bool {
        let min_accepted = self.scores[candidate];
        let ctx = ScoreCtx {
            vectors,
            dim,
            sim,
            base: &vectors[us(self.nodes[candidate]) * dim..us(self.nodes[candidate]) * dim + dim],
        };
        if candidate == unchecked[cursor] {
            for i in (0..candidate).rev() {
                if ctx.score(us(self.nodes[i])) >= min_accepted {
                    return true;
                }
            }
        } else {
            for &u in unchecked[..=cursor].iter().rev() {
                if ctx.score(us(self.nodes[u])) >= min_accepted {
                    return true;
                }
            }
        }
        false
    }

    fn remove_index(&mut self, idx: usize) {
        self.nodes.remove(idx);
        self.scores.remove(idx);
        if idx < self.sorted {
            self.sorted -= 1;
        }
    }

    /// Adds an incoming link; when full, evicts the least-diverse neighbor (Lucene's
    /// `addAndEnsureDiversity`).
    fn add_and_ensure_diversity(
        &mut self,
        node: u32,
        score: f32,
        owner_ctx: &ScoreCtx,
        vectors: &[f32],
        dim: usize,
        sim: VectorSim,
    ) {
        self.add_out_of_order(node, score);
        if self.nodes.len() < self.max {
            return;
        }
        let worst = self.find_worst_non_diverse(owner_ctx, vectors, dim, sim);
        self.remove_index(worst);
    }
}

/// Builds the HNSW graph over row-major vectors (Lucene's `HnswGraphBuilder`,
/// single-threaded). The builder owns the vectors so construction methods can borrow
/// vectors and graph independently.
pub(crate) struct HnswBuilder {
    m: usize,
    ml: f64,
    beam_width: usize,
    dim: usize,
    sim: VectorSim,
    vectors: Vec<f32>,
    levels: Vec<Vec<Vec<Edge>>>,
    entry: u32,
    /// Level of `entry`: the entry node is the first node that reached the graph's
    /// top level (Lucene's `tryPromoteNewEntryNode`).
    entry_level: u8,
    /// Each node's own top level (Lucene's `nodesOnLevel` membership).
    node_levels: Vec<u8>,
    random: LevelRandom,
}

impl HnswBuilder {
    pub(crate) fn new(
        vectors: Vec<f32>,
        dim: usize,
        sim: VectorSim,
        max_conn: u32,
        beam_width: u32,
        seed: u64,
    ) -> Self {
        let m = usize::try_from(max_conn).unwrap_or(16).max(1);
        let ml = if m == 1 { 1.0 } else { 1.0 / (m as f64).ln() };
        Self {
            m,
            ml,
            beam_width: usize::try_from(beam_width).unwrap_or(100).max(1),
            dim,
            sim,
            vectors,
            levels: vec![Vec::new()],
            entry: NO_ENTRY,
            entry_level: 0,
            node_levels: Vec::new(),
            random: LevelRandom::new(seed),
        }
    }

    fn random_level(&mut self) -> u8 {
        // avoid 0.0 (log(0) is undefined), as in Lucene's `getRandomGraphLevel`
        let u = loop {
            let u = self.random.next_f64();
            if u > 0.0 {
                break u;
            }
        };
        ((-(u.ln()) * self.ml).floor() as i64).clamp(0, i64::from(u8::MAX)) as u8
    }

    fn ensure_levels(&mut self, node: usize, node_level: u8) {
        for level in 0..=usize::from(node_level) {
            if level >= self.levels.len() {
                self.levels.push(Vec::new());
            }
            let layer = &mut self.levels[level];
            if layer.len() <= node {
                layer.resize_with(node + 1, Vec::new);
            }
        }
    }

    /// Lucene's `addGraphNode`: add the node to its levels, search top-down (keeping only
    /// the best entry per level above the node's level), beam-search its levels, then
    /// connect bottom-up with the diversity heuristic.
    fn add_graph_node(&mut self, node: usize) {
        let node_level = self.random_level();
        let max_level = self.levels.len() - 1;
        self.ensure_levels(node, node_level);
        self.node_levels.resize(node + 1, 0);
        self.node_levels[node] = node_level;
        if self.entry == NO_ENTRY {
            self.entry = u32::try_from(node).unwrap_or(NO_ENTRY);
            self.entry_level = node_level;
            return;
        }
        let query = self.vector(node);
        // levels above the graph's top get no connections yet (Lucene connects
        // `min(nodeLevel, curMaxLevel)` levels, then promotes the node as the entry)
        let connected_top = usize::from(node_level).min(max_level);

        // top-down: for levels above the node's level, keep only the best entry point
        let mut eps: Vec<u32> = vec![self.entry];
        for level in (connected_top + 1..=max_level).rev() {
            let mut results = TopKCollector::new(1);
            let mut candidates = UnboundedCandidates::new();
            let mut visited = VisitedSet::new(self.levels[0].len());
            let ctx = SearchCtx {
                vectors: &self.vectors,
                dim: self.dim,
                sim: self.sim,
                query,
                levels: &self.levels,
            };
            search_level(
                &ctx,
                level,
                &eps,
                &mut results,
                &mut candidates,
                &mut visited,
            );
            // Lucene takes the best RESULT (k=1 collector), not a candidate-queue pop
            match results
                .heap
                .iter()
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .map(|h| h.1)
            {
                Some(n) => eps = vec![n],
                None => break,
            }
        }

        // beam-search the node's own levels, top-down, remembering candidates
        let mut scratch: Vec<NeighborArray> = Vec::new();
        for level in (0..=connected_top).rev() {
            let mut results = TopKCollector::new(self.beam_width);
            let mut candidates = UnboundedCandidates::new();
            let mut visited = VisitedSet::new(self.levels[0].len());
            let ctx = SearchCtx {
                vectors: &self.vectors,
                dim: self.dim,
                sim: self.sim,
                query,
                levels: &self.levels,
            };
            search_level(
                &ctx,
                level,
                &eps,
                &mut results,
                &mut candidates,
                &mut visited,
            );
            // drain the result set worst-to-best (Lucene's `popToScratch`)
            results.heap.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut arr = NeighborArray::new_ascending(self.beam_width);
            for (score, n) in results.heap.drain(..) {
                arr.add_in_order(n, score);
            }
            // next level's entry points: the nodes just found (Lucene's
            // `popUntilNearestKNodes` keeps the full k)
            if arr.size() > 0 {
                eps.clone_from(&arr.nodes);
            }
            scratch.push(arr);
        }

        // connect bottom-up
        for (i, candidates) in scratch.iter().enumerate() {
            let level = connected_top - i;
            self.add_diverse_neighbors(level, node, candidates);
        }
        if node_level > self.entry_level {
            self.entry = u32::try_from(node).unwrap_or(NO_ENTRY);
            self.entry_level = node_level;
        }
    }

    fn vector(&self, ord: usize) -> &[f32] {
        let at = ord * self.dim;
        &self.vectors[at..at + self.dim]
    }

    /// Lucene's `addDiverseNeighbors` + `selectAndLinkDiverse`: select the new node's
    /// neighbors best-first under the diversity heuristic, then link selected candidates
    /// back to the new node (evicting the least diverse when a list is full).
    fn add_diverse_neighbors(&mut self, level: usize, node: usize, candidates: &NeighborArray) {
        let max_conn = if level == 0 { self.m * 2 } else { self.m };
        let mut mask = vec![false; candidates.size()];
        // select the new node's own neighbors: a candidate is kept only if it is closer
        // to the target than to any already-selected neighbor (Lucene scores the selected
        // neighbors through the candidate: `setScoringOrdinal(cNode)`)
        {
            let mut selected = NeighborArray::new(max_conn);
            let mut i = candidates.size();
            while selected.size() < max_conn {
                if i == 0 {
                    break;
                }
                i -= 1;
                let c_node = candidates.nodes[i];
                if us(c_node) == node {
                    continue;
                }
                let c_score = candidates.scores[i];
                let ctx = ScoreCtx {
                    vectors: &self.vectors,
                    dim: self.dim,
                    sim: self.sim,
                    base: self.vector(us(c_node)),
                };
                if diversity_check(c_score, &selected, &ctx) {
                    mask[i] = true;
                    selected.add_in_order(c_node, c_score);
                }
            }
            self.levels[level][node] = selected.nodes.into_iter().zip(selected.scores).collect();
        }
        // link selected candidates back to the new node with eviction; every score in the
        // neighbor's list is relative to the neighbor itself (Lucene's `setScoringOrdinal`)
        for (&selected, (&c_node, &c_score)) in mask
            .iter()
            .zip(candidates.nodes.iter().zip(&candidates.scores))
        {
            if !selected {
                continue;
            }
            let nbr = us(c_node);
            let nbr_score = c_score;
            let mut arr = NeighborArray::new(max_conn);
            for (n, s) in std::mem::take(&mut self.levels[level][nbr]) {
                arr.add_in_order(n, s);
            }
            arr.sorted = arr.nodes.len();
            let owner_ctx = ScoreCtx {
                vectors: &self.vectors,
                dim: self.dim,
                sim: self.sim,
                base: self.vector(nbr),
            };
            arr.add_and_ensure_diversity(
                u32::try_from(node).unwrap_or(NO_ENTRY),
                nbr_score,
                &owner_ctx,
                &self.vectors,
                self.dim,
                self.sim,
            );
            // the on-graph form keeps edges sorted by score so later constructions can
            // drain them in order (Lucene keeps the sorted/unsorted split instead)
            let mut pairs: Vec<Edge> = arr.nodes.into_iter().zip(arr.scores).collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            self.levels[level][nbr] = pairs;
        }
    }
}

/// Lucene's `diversityCheck`: keep the candidate only if it is closer to the target than
/// to every neighbor selected so far.
fn diversity_check(score: f32, selected: &NeighborArray, ctx: &ScoreCtx) -> bool {
    for i in 0..selected.size() {
        if ctx.score(us(selected.nodes[i])) >= score {
            return false;
        }
    }
    true
}

/// Builds a complete [`VectorField`] over row-major `vectors` (`count` rows of `dim`),
/// returning it with each node's top level (which nodes exist on which level —
/// the graph itself only stores the adjacency).
pub(crate) fn build_graph(vectors: Vec<f32>, dim: usize, sim: VectorSim) -> (VectorField, Vec<u8>) {
    let count = vectors.len() / dim.max(1);
    let mut builder = HnswBuilder::new(
        vectors,
        dim,
        sim,
        DEFAULT_M,
        DEFAULT_BEAM_WIDTH,
        42, // Lucene's DEFAULT_RAND_SEED
    );
    for node in 0..count {
        builder.add_graph_node(node);
    }
    let field = VectorField {
        dim,
        sim,
        vectors: builder.vectors,
        levels: builder.levels,
        entry: builder.entry,
    };
    (field, builder.node_levels)
}

/// Builds a complete [`VectorField`] over row-major `vectors` (`count` rows of `dim`).
pub(crate) fn build_field(vectors: Vec<f32>, dim: usize, sim: VectorSim) -> VectorField {
    build_graph(vectors, dim, sim).0
}

/// Writes the field as `.vec` (project format v1): header, flat vectors, per-level
/// adjacency (scores are not serialized).
pub(crate) fn encode(field: &VectorField, out: &mut Out) {
    let count = field.len();
    out.write_vint(FORMAT_VERSION);
    out.write_vint(u32::try_from(count).unwrap_or(u32::MAX));
    out.write_vint(u32::try_from(field.dim).unwrap_or(u32::MAX));
    out.write_byte(field.sim.to_byte());
    out.write_vint(u32::try_from(field.levels.len()).unwrap_or(u32::MAX));
    out.write_vint(field.entry);
    for v in &field.vectors {
        out.write_int(v.to_bits());
    }
    for level in &field.levels {
        out.write_vint(u32::try_from(level.len()).unwrap_or(u32::MAX));
        for (ord, nbrs) in level.iter().enumerate() {
            out.write_vint(u32::try_from(ord).unwrap_or(u32::MAX));
            out.write_vint(u32::try_from(nbrs.len()).unwrap_or(u32::MAX));
            for &(n, _) in nbrs {
                out.write_vint(n);
            }
        }
    }
}

/// Per-segment container: every field's payload prefixed by its field number
/// (`number vint`, then [`encode`]'s self-delimiting bytes).
pub(crate) fn encode_all(
    mut fields: BTreeMap<u32, Vec<f32>>,
    infos: &crate::index::field_infos::FieldInfos,
    out: &mut Out,
) {
    for (number, vectors) in fields.iter_mut().collect::<Vec<_>>() {
        let Some(info) = infos.by_number(*number) else {
            continue;
        };
        let Some((dim, sim)) = info.vector else {
            continue;
        };
        out.write_vint(*number);
        let field = build_field(
            std::mem::take(vectors),
            usize::try_from(dim).unwrap_or(1),
            sim,
        );
        encode(&field, out);
    }
}

/// Parses a whole `.vec` payload into field-numbered [`VectorField`]s.
pub(crate) fn parse_all(data: &[u8]) -> Result<BTreeMap<u32, VectorField>> {
    let mut input = In::new(data, 0);
    let mut out = BTreeMap::new();
    while input.pos < data.len() {
        let number = input.read_vint();
        let field = parse_rest(&mut input)?;
        out.insert(number, field);
    }
    Ok(out)
}

/// [`parse`] continuing from an existing cursor (the container stores payloads back to
/// back with no lengths).
fn parse_rest(input: &mut In) -> Result<VectorField> {
    if input.read_vint() != FORMAT_VERSION {
        return Err(corrupt("unsupported .vec format version"));
    }
    let count = input.read_vint() as usize;
    let dim = input.read_vint() as usize;
    let sim = VectorSim::from_byte(input.read_byte())
        .ok_or_else(|| corrupt("unknown vector similarity"))?;
    let num_levels = input.read_vint() as usize;
    let entry = input.read_vint();
    let mut vectors = Vec::with_capacity(count.saturating_mul(dim));
    for _ in 0..count.saturating_mul(dim) {
        vectors.push(read_f32(input));
    }
    let mut levels = Vec::with_capacity(num_levels);
    for _ in 0..num_levels {
        let n = input.read_vint() as usize;
        let mut level = vec![Vec::new(); n];
        for _ in 0..n {
            let ord = input.read_vint() as usize;
            let degree = input.read_vint() as usize;
            let mut nbrs = Vec::with_capacity(degree);
            for _ in 0..degree {
                nbrs.push((input.read_vint(), f32::NAN));
            }
            if ord < n {
                level[ord] = nbrs;
            }
        }
        levels.push(level);
    }
    Ok(VectorField {
        dim,
        sim,
        vectors,
        levels,
        entry,
    })
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::suboptimal_flops,
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    use super::*;

    fn vec_for(doc: usize, dim: usize) -> Vec<f32> {
        let mut state = (doc as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF;
        let mut out = Vec::with_capacity(dim);
        for _ in 0..dim {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.push(((z >> 40) as f32 / (1 << 24) as f32) * 2.0 - 1.0);
        }
        out
    }

    #[test]
    fn graph_structure_sanity() {
        let dim = 8usize;
        let n = 300usize;
        let mut flat = Vec::new();
        for d in 0..n {
            flat.extend_from_slice(&vec_for(d, dim));
        }
        let field = build_field(flat, dim, VectorSim::Euclidean);
        // degree stats on layer 0
        let degs: Vec<usize> = field.levels[0].iter().map(Vec::len).collect();
        let avg: f64 = degs.iter().sum::<usize>() as f64 / degs.len() as f64;
        eprintln!(
            "DBG avg degree {avg:.2} min {} max {}",
            degs.iter().min().unwrap_or(&0),
            degs.iter().max().unwrap_or(&0)
        );
        // reachability from the entry on layer 0
        let mut seen = vec![false; n];
        let mut stack = vec![field.entry];
        while let Some(x) = stack.pop() {
            if seen[us(x)] {
                continue;
            }
            seen[us(x)] = true;
            for &(nb, _) in &field.levels[0][us(x)] {
                stack.push(nb);
            }
        }
        let reach = seen.iter().filter(|x| **x).count();
        eprintln!(
            "DBG entry {} reachable {reach}/{n} levels {}",
            field.entry,
            field.levels.len()
        );
        assert!(reach * 10 >= n * 9, "graph poorly connected: {reach}/{n}");
    }
}
