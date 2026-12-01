//! DeepSeek-V4.1's step tables, written into one host copy of the device table buffer: the port of `_fill_positions`
//! and `_fill_tokens` (`resin_models_gaudi/deepseek_v41/model.py`) for decode and prefill shapes, byte for byte
//! (the numpy code is the reference while it exists).

// Index loops over columns and rows keep the code parallel to the numpy reference it must match.
#![allow(clippy::needless_range_loop)]

pub mod context;

use crate::tables::{Words, words};

pub const PAGE_TOKENS: i64 = 128;
pub const HISTORY_TOKENS: i64 = 256;
pub const PAGE_ROWS: i64 = 129;
pub const INDEX_ROWS: i64 = 33;
pub const PAIR_ROWS: i64 = PAGE_ROWS + INDEX_ROWS;
pub const INDEX_KEYS: i64 = 2048;
/// pending-state rows per (WINDOW block, ratio-2 owner): slot (position / 2) % PENDING_SLOTS (cache.PENDING_SLOTS)
pub const PENDING_SLOTS: i64 = 4;
const LANES: usize = (INDEX_KEYS / PAGE_TOKENS) as usize;
const ROPE: usize = 128;

/// A layer that owns a compressed cache: its ratio, its pages per HISTORY block and its row offset in a block.
#[derive(Clone, Debug)]
pub struct Owner {
    pub ratio: i64,
    pub pages: i64,
    pub offset: i64,
}

/// The host side of the Engram hash: compressed ids and the per-layer multipliers (layers x n).
#[derive(Clone, Debug)]
pub struct Engram {
    pub token_map: Vec<i64>,
    pub pad_id: i64,
    pub multipliers: Vec<i64>,
    pub n: usize,
    pub heads: usize,
    pub layers: usize,
    /// (layers, n - 1, heads): the moduli of each layer's hash columns
    pub primes: Vec<i64>,
    /// (layers, (n - 1) heads): each column's first row in its layer's table
    pub offsets: Vec<i64>,
}

/// What every step's tables depend on besides the step itself.
#[derive(Clone, Debug)]
pub struct Model {
    pub heads: i64,
    pub index_heads: i64,
    pub sliding_window: i64,
    pub layer_rows: Vec<i64>,
    pub owners: Vec<Owner>,
    /// indices into `owners` of the ratio-2 owners (with pending tokens), in that order
    pub pending: Vec<usize>,
    /// HISTORY table width of a column (latent pages of a ratio-1 owner)
    pub pages: usize,
    pub kmax: i64,
    pub kc: i64,
    /// (ratio of the candidate source layer, candidate_topk_blocks), if there is one
    pub candidate: Option<(i64, i64)>,
    pub engram: Option<Engram>,
    /// decode steps whose columns see more index keys select by radix passes (`RADIX_MIN`)
    pub radix_min: i64,
    /// a prefill step whose every column sees more entries than `prefilter_min` (and 8 x the blocks) selects from
    /// its `prefilter_blocks` best blocks of 8 (`PREFILTER_BLOCKS`, `PREFILTER_MIN`; 0 blocks: never)
    pub prefilter_blocks: i64,
    pub prefilter_min: i64,
    /// a prefill step whose columns see at most this many compressed entries attends densely (`DENSE_KEYS`)
    pub dense_keys: i64,
    /// the image marker token id of a vision checkpoint (0: no vision tower; image columns, whose token is
    /// the marker, take no part in an n-gram and route with the gate's second bias)
    pub marker: i64,
    /// the media of the plan being filled: each image's prompt position, aligned height and width,
    /// first aligner row, and the plan row that carries it (the runner sets it per plan;
    /// ``resin_models_gaudi.deepseek_v41.vision``). The row is what keeps two requests of one step
    /// apart: a prefill step fills its rows one at a time, so without it a row lists the images of
    /// every row of the step, and the merge takes the first one whose span holds a column (story 19)
    pub media: Vec<(i64, i64, i64, i64, usize)>,
}

/// Byte offsets of one shape's tables in a host copy.
#[derive(Clone, Debug, Default)]
pub struct Tables {
    pub t: usize,
    pub prefill: bool,
    /// columns per window and index slot (`Shape.qb`)
    pub qb: usize,
    pub win_slots: usize,
    /// window pages per slot (`Shape.win_keys` / PAGE_TOKENS)
    pub win_pages: usize,
    /// ratio-2 groups a step can complete (`Shape.groups2`)
    pub groups2: usize,
    pub ix_slots: usize,
    pub nbytes: usize,
    /// byte ranges zeroed before a fill (all but the tables written whole)
    pub zero: Vec<(usize, usize)>,
    pub tok: usize,
    pub meta: usize,
    pub cs: [usize; 2],
    pub cs_inv: [usize; 2],
    pub cs_g2: usize,
    pub cs_g1: usize,
    /// per owner
    pub cmp_store: Vec<usize>,
    /// per pending owner
    pub cmp_groups: Vec<usize>,
    pub cmp_rows: Vec<usize>,
    pub slots: usize,
    /// per layer (and DSpark stage)
    pub rows: Vec<usize>,
    pub lat: Vec<usize>,
    pub ix_visb: usize,
    /// the padded block counts of the ratio that is not the candidate source's (`_visb`)
    pub ix_visb2: usize,
    pub ix_visc: usize,
    /// per candidate launch
    pub ixc: Vec<usize>,
    pub ix_vis: [usize; 2],
    pub cmp_blocks: [usize; 2],
    /// per ratio and launch
    pub ix: [Vec<usize>; 2],
    /// per ratio, launch and owner of that ratio (in owner order)
    pub ix_owner: [Vec<Vec<usize>>; 2],
    /// per Engram layer: (its ids table, its index among the checkpoint's Engram layers). Every step with
    /// Engram layers hashes its ids on the host, so its decode shapes carry these too.
    pub engram_ids: Vec<(usize, usize)>,
    /// a prefill shape with the dense compressed attention: per ratio its slots, and per owner its latent pages
    pub cslots: Option<[usize; 2]>,
    pub cmp_lat: Vec<usize>,
    /// a decode shape with DSpark: its draft step's (block indices, block slots, anchors)
    pub draft: Option<(usize, usize, usize)>,
    /// a vision model's media table (usize::MAX: none): `VMETA_MAX` (start column, aligned height
    /// and width, aligner row base) groups; the merge stops at the first group whose start is < 0
    pub vmeta: usize,
}

/// The images one step's media table (`vit.vmeta`) can carry: 32 (start, height, width, base)
/// groups of 4 words, plus the (-1, 0, 0, 0) end marker the fill writes after the live groups.
/// The kernel's per-column scan stops on that marker, so its cost is linear in the request's
/// images, not in this bound.
pub const VMETA_MAX: usize = 32;
/// The words of that table: `VMETA_MAX` groups and the end marker.
pub const VMETA_WORDS: usize = 4 * (VMETA_MAX + 1);

/// The media row of an image that the fill being written may not list: every row of the step but
/// the one it is filling (story 19).
pub const MEDIA_ROW_NONE: usize = usize::MAX;

/// The media row to hand an image that the plan's row `own` carries, for the fill of plan row `r`:
/// the row's own value when they are the same plan row, and `MEDIA_ROW_NONE` otherwise. A prefill
/// chunk says which plan row it is by its one row's step column, which `prefill_row` pushes as 0.
pub fn media_row(own: usize, r: usize) -> usize {
    if own == r { 0 } else { MEDIA_ROW_NONE }
}

/// One step's rows (sequences), flat: per row its first column, first position and token count, its WINDOW
/// block rows and ids from logical block `window_first`, its HISTORY block rows from block 0, and its tokens
/// before pos0 (`*_indptr` delimit each row's part).
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub column: &'a [i64],
    pub pos0: &'a [i64],
    pub real: &'a [i64],
    pub window_first: &'a [i64],
    pub window_indptr: &'a [i64],
    pub window: &'a [i64],
    pub window_ids: &'a [i64],
    pub history_indptr: &'a [i64],
    pub history: &'a [i64],
    pub before_indptr: &'a [i64],
    pub before: &'a [i64],
}

impl Rows<'_> {
    fn len(&self) -> usize {
        self.column.len()
    }

    fn part<'b>(values: &'b [i64], indptr: &[i64], row: usize) -> &'b [i64] {
        &values[indptr[row] as usize..indptr[row + 1] as usize]
    }

    fn validate(&self) -> Result<(), String> {
        let rows = self.len();
        if rows == 0 {
            return Err("a step needs at least one row".into());
        }
        for (name, len) in [
            ("pos0", self.pos0.len()),
            ("real", self.real.len()),
            ("window_first", self.window_first.len()),
        ] {
            if len != rows {
                return Err(format!("{name} has {len} entries for {rows} rows"));
            }
        }
        for (name, indptr, values) in [
            ("window", self.window_indptr, self.window.len()),
            ("history", self.history_indptr, self.history.len()),
            ("before", self.before_indptr, self.before.len()),
        ] {
            if indptr.len() != rows + 1
                || indptr[0] != 0
                || indptr.windows(2).any(|pair| pair[0] > pair[1])
                || indptr[rows] as usize != values
            {
                return Err(format!("{name}_indptr does not delimit {rows} rows"));
            }
        }
        if self.window_ids.len() != self.window.len() {
            return Err("window_ids and window differ in length".into());
        }
        Ok(())
    }
}

/// Which op variants a step needs (`counts` in the Python fill).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub sparse: bool,
    pub cand: bool,
    pub ixc: usize,
    pub radix: [bool; 2],
    pub ix: [usize; 2],
    /// per ratio: a prefill step's prefiltered selection, its dense attention
    pub pf: [bool; 2],
    pub dense: [bool; 2],
}

/// NumPy indexing of a padded row: negative indices count from the end of the padded width; past a row's own
/// values, the padding.
fn padded(values: &[i64], width: usize, index: i64, pad: i64) -> Result<i64, String> {
    let index = if index < 0 {
        index + width as i64
    } else {
        index
    };
    if index < 0 || index as usize >= width {
        return Err(format!("index {index} is outside a row of {width}"));
    }
    Ok(values.get(index as usize).copied().unwrap_or(pad))
}

/// NumPy indexing of a row's own values (negative indices count from its end).
fn own(values: &[i64], index: i64) -> Result<i64, String> {
    let len = values.len() as i64;
    let at = if index < 0 { index + len } else { index };
    if at < 0 || at >= len {
        return Err(format!("index {index} is outside a row of {len}"));
    }
    Ok(values[at as usize])
}

fn rope(table: &[f32], position: i64) -> Result<&[f32], String> {
    let start = usize::try_from(position)
        .ok()
        .and_then(|row| row.checked_mul(ROPE))
        .filter(|&start| start + ROPE <= table.len())
        .ok_or_else(|| format!("position {position} has no rotation table row"))?;
    Ok(&table[start..start + ROPE])
}

/// Write a step's tables into `host` (a host copy of at least `tables.nbytes` bytes, 4-byte aligned).
/// `cs_all[r]` holds every position's rotation table for rope config r (positions x 128). Without `with_tokens`
/// this is `_fill_positions` (all but the tokens and their Engram rows); with it, `_fill`. `tokens` (None: the
/// device's) are the step's tokens, needed with them for rows of several columns. `floor`: no window reaches
/// before that position (`_stage`'s floor, slot lane 6). `stage` (`None`: no staging is filled): the pinned
/// copies the uploading step's `eg_gather` reads, which the fill writes along with the tables.
#[allow(clippy::too_many_arguments)]
pub fn fill(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    positions: &[i64],
    tokens: Option<&[i64]>,
    with_tokens: bool,
    floor: Option<i64>,
    cs_all: [&[f32]; 2],
    stage: Option<EngramStage<'_>>,
) -> Result<Counts, String> {
    rows.validate()?;
    let t = tables.t;
    let n = positions.len();
    if n == 0 || n > t {
        return Err(format!("{n} positions for a step of {t} columns"));
    }
    if tables.prefill && rows.len() != 1 {
        return Err("a prefill step runs one row".into());
    }
    if host.len() < tables.nbytes || !tables.nbytes.is_multiple_of(4) {
        return Err("the host copy is too small or misaligned".into());
    }
    for &(lo, hi) in &tables.zero {
        host[lo..hi].fill(0);
    }
    let mut w = words(host, tables.nbytes)?;
    let qb = tables.qb.max(1);
    let r_count = rows.len();
    let page = PAGE_TOKENS;

    w.set(tables.meta, 0, positions[0]);
    w.set(tables.meta, 1, n as i64);
    w.set(tables.meta, 2, 0);
    w.set(tables.meta, 3, 0);
    let mut pos = vec![0i64; t];
    pos[..n].copy_from_slice(positions);
    for r in 0..2 {
        for (column, &position) in pos.iter().enumerate() {
            let cs = rope(cs_all[r], position)?;
            for (lane, &value) in cs.iter().enumerate() {
                w.set_f32(tables.cs[r], column * ROPE + lane, value);
                w.set_f32(
                    tables.cs_inv[r],
                    column * ROPE + lane,
                    if lane < 64 { value } else { -value },
                );
            }
        }
    }

    // each row's blocks: WINDOW rows and ids from logical block window_first (padded with 0), HISTORY rows from
    // block 0 (padded with -1 to at least the model's page count)
    let window_width = (0..r_count)
        .map(|k| Rows::part(rows.window, rows.window_indptr, k).len())
        .max()
        .unwrap_or(0);
    let history_width = (0..r_count)
        .map(|k| Rows::part(rows.history, rows.history_indptr, k).len())
        .max()
        .unwrap_or(0)
        .max(model.pages);
    let window = |k: usize| Rows::part(rows.window, rows.window_indptr, k);
    let window_ids = |k: usize| Rows::part(rows.window_ids, rows.window_indptr, k);
    let history = |k: usize| Rows::part(rows.history, rows.history_indptr, k);
    let mut prev_id = vec![0i64; r_count];
    let mut col_row = vec![-1i64; t];
    let mut slot_rows: Vec<(usize, i64)> = Vec::new();
    for k in 0..r_count {
        let (column, pos0, real) = (rows.column[k], rows.pos0[k], rows.real[k]);
        if real < 1 || column < 0 || (column + real) as usize > t {
            return Err(format!(
                "row {k} spans columns {column}..{} of {t}",
                column + real
            ));
        }
        if pos0 > 0 {
            prev_id[k] = own(window_ids(k), (pos0 - 1) / page - rows.window_first[k])?;
        }
        for c in column..column + real {
            col_row[c as usize] = k as i64;
        }
        for b0 in (0..real).step_by(qb) {
            slot_rows.push((k, b0));
        }
    }
    let cols: Vec<usize> = (0..t).filter(|&c| col_row[c] >= 0).collect();
    let live = |c: usize| col_row[c] >= 0;
    let mut win = vec![0i64; t];
    let mut win_id = vec![0i64; t];
    for &c in &cols {
        let k = col_row[c] as usize;
        let block = pos[c] / page - rows.window_first[k];
        win[c] = padded(window(k), window_width, block, 0)?;
        win_id[c] = padded(window_ids(k), window_width, block, 0)?;
    }
    let last: Vec<i64> = (0..r_count)
        .map(|k| rows.pos0[k] + rows.real[k] - 1)
        .collect();

    // window slots, and every layer's window pages and store rows
    let sliding = model.sliding_window;
    let (win_slots, pages) = (tables.win_slots, tables.win_pages);
    if slot_rows.len() > win_slots {
        return Err(format!(
            "{} window slots for a step of {win_slots}",
            slot_rows.len()
        ));
    }
    for s in 0..win_slots {
        w.set(tables.slots, s * 8, -1);
    }
    let mut lat0 = vec![-1i64; win_slots * pages];
    // per slot: its row, first query position and first column
    let mut slot_q0 = Vec::with_capacity(slot_rows.len());
    for (s, &(k, b0)) in slot_rows.iter().enumerate() {
        let q0 = rows.pos0[k] + b0;
        let key0 = (q0 - (sliding - 1)).max(0) / page * page;
        let col0 = rows.column[k] + b0;
        slot_q0.push((k, q0, col0));
        let values = [
            0,
            model.heads * col0,
            q0,
            key0,
            last[k] + 1,
            0,
            floor.unwrap_or(0),
            sliding,
        ];
        for (lane, value) in values.into_iter().enumerate() {
            w.set(tables.slots, s * 8 + lane, value);
        }
        for p in 0..pages {
            let pg = key0 / page + p as i64;
            if pg <= last[k] / page {
                lat0[s * pages + p] =
                    padded(window(k), window_width, pg - rows.window_first[k], 0)?;
            }
        }
    }
    for (&lat, &offset) in tables.lat.iter().zip(&model.layer_rows) {
        for (index, &value) in lat0.iter().enumerate() {
            w.set(lat, index, if value >= 0 { value + offset } else { -1 });
        }
    }
    for (&table, &offset) in tables.rows.iter().zip(&model.layer_rows) {
        w.fill(table, t * 8, -1);
        for &c in &cols {
            let slot = pos[c] % page;
            w.set(table, c * 8, win[c] + slot + offset);
            w.set(table, c * 8 + 3, win[c] + page + offset);
            w.set(table, c * 8 + 4, slot);
        }
    }

    // compressor: ratio-2 groups (completed at odd positions) and pending tokens, ratio-1 entries
    let odd: Vec<usize> = cols.iter().copied().filter(|&c| pos[c] % 2 == 1).collect();
    let groups2 = tables.groups2;
    if odd.len() > groups2 {
        return Err(format!(
            "{} ratio-2 groups for a step of {groups2}",
            odd.len()
        ));
    }
    let mut entries2 = vec![-1i64; groups2];
    for (g, &c) in odd.iter().enumerate() {
        entries2[g] = pos[c] / 2;
    }
    if !model.pending.is_empty() {
        for (g, &entry) in entries2.iter().enumerate() {
            let cs = rope(cs_all[1], if entry >= 0 { 2 * entry } else { 0 })?;
            for (lane, &value) in cs.iter().enumerate() {
                w.set_f32(tables.cs_g2, g * ROPE + lane, value);
            }
        }
    }
    let npend = model.pending.len() as i64;
    // the pending-state row of owner i for the token at `position` in WINDOW block `block`
    let pending_row = |block: i64, i: usize, position: i64| {
        (block * npend + i as i64) * PENDING_SLOTS + position / 2 % PENDING_SLOTS
    };
    for (i, (&groups, &pend)) in tables.cmp_groups.iter().zip(&tables.cmp_rows).enumerate() {
        for (g, &c) in odd.iter().enumerate() {
            let k = col_row[c] as usize;
            let inside = pos[c] > rows.pos0[k];
            w.set(groups, g * 4, if inside { c as i64 - 1 } else { -1 });
            w.set(groups, g * 4 + 1, c as i64);
            w.set(
                groups,
                g * 4 + 2,
                if inside {
                    0
                } else {
                    pending_row(prev_id[k], i, pos[c] - 1)
                },
            );
        }
        // the columns whose pending state is stored: a prefill row's last column when its position is even (the
        // next chunk or step completes the group); every even column of a decode or verify row, since a
        // rejected draft can end the committed range at any of them, each in the slot of its position
        w.fill(pend, t, -1);
        for &c in &cols {
            let k = col_row[c] as usize;
            let stored = if tables.prefill {
                c as i64 == rows.column[k] + rows.real[k] - 1 && last[k] % 2 == 0
            } else {
                pos[c] % 2 == 0
            };
            if stored {
                w.set(pend, c, pending_row(win_id[c], i, pos[c]));
            }
        }
    }
    if model.pending.len() < model.owners.len() {
        for (c, &position) in pos.iter().enumerate() {
            let cs = rope(cs_all[1], if live(c) { position } else { 0 })?;
            for (lane, &value) in cs.iter().enumerate() {
                w.set_f32(tables.cs_g1, c * ROPE + lane, value);
            }
        }
    }
    for (owner, &store) in model.owners.iter().zip(&tables.cmp_store) {
        let entries: Vec<(usize, i64, usize)> = if owner.ratio > 1 {
            w.fill(store, groups2 * 8, -1);
            odd.iter()
                .enumerate()
                .map(|(g, &c)| (g, entries2[g], col_row[c] as usize))
                .collect()
        } else {
            w.fill(store, t * 8, -1);
            cols.iter()
                .map(|&c| (c, pos[c], col_row[c] as usize))
                .collect()
        };
        for (g, j, k) in entries {
            let p = j / page;
            let row = padded(history(k), history_width, p / owner.pages, -1)?
                + owner.offset
                + PAIR_ROWS * (p % owner.pages);
            let e = j % page;
            w.set(store, g * 8, row + e);
            w.set(store, g * 8 + 2, 4 * (row + PAGE_ROWS) + e);
            w.set(store, g * 8 + 5, row + PAGE_ROWS + INDEX_ROWS - 1);
            w.set(store, g * 8 + 6, e);
            w.set(store, g * 8 + 3, row + page);
            w.set(store, g * 8 + 4, e);
        }
    }

    // indexer: visible entries, compressed pages, index launches
    let mut counts = Counts {
        sparse: false,
        cand: true,
        ..Counts::default()
    };
    for (ri, ratio) in [(0usize, 1i64), (1usize, 2i64)] {
        let vis: Vec<i64> = (0..t)
            .map(|c| if live(c) { (pos[c] + 1) / ratio } else { 0 })
            .collect();
        for (c, &value) in vis.iter().enumerate() {
            w.set(tables.ix_vis[ri], c, value);
        }
        let most = vis.iter().copied().max().unwrap_or(0);
        counts.radix[ri] = !tables.prefill && most > model.radix_min;
        let visb = |w: &mut Words<'_>, table: usize| {
            for (c, &value) in vis.iter().enumerate() {
                let blocks = (value + 7) / 8;
                w.set(table, c, ((blocks + 63) / 64 * 64).min(model.kmax / 8));
            }
        };
        // a prefill step whose every column sees many entries: blocks of 8 entries, in whole groups of 64 for
        // ix_thr, and the packed entries
        counts.pf[ri] = tables.prefill
            && model.prefilter_blocks > 0
            && cols
                .iter()
                .all(|&c| vis[c] > model.prefilter_min.max(8 * model.prefilter_blocks));
        if counts.pf[ri] {
            let candidate_ratio = model.candidate.is_none_or(|(r, _)| r == ratio);
            visb(
                &mut w,
                if candidate_ratio {
                    tables.ix_visb
                } else {
                    tables.ix_visb2
                },
            );
            for c in 0..t {
                w.set(
                    tables.ix_visc,
                    c,
                    if live(c) {
                        8 * model.prefilter_blocks
                    } else {
                        0
                    },
                );
            }
        }
        // a prefill step whose columns see few entries: a slot per query block over entries 0 .. klen - 1 (what
        // its last column sees), and the owners' latent pages of those entries
        counts.dense[ri] = tables.cslots.is_some()
            && model.dense_keys > 0
            && cols.iter().all(|&c| vis[c] <= model.dense_keys);
        if let Some(cslots) = tables.cslots.filter(|_| counts.dense[ri]) {
            let table = cslots[ri];
            w.fill(table, win_slots * 8, 0);
            for s in 0..win_slots {
                w.set(table, s * 8, -1);
            }
            let dense_pages = (model.dense_keys / page) as usize;
            let owners: Vec<(usize, &Owner)> = model
                .owners
                .iter()
                .enumerate()
                .filter(|(_, o)| o.ratio == ratio)
                .collect();
            for &(o, _) in &owners {
                w.fill(tables.cmp_lat[o], win_slots * dense_pages, -1);
            }
            for (s, &(k, q0, col0)) in slot_q0.iter().enumerate() {
                let klen = (q0 + qb as i64).min(last[k] + 1) / ratio;
                for (lane, value) in [0, model.heads * col0, q0, 0, klen, col0, ratio, 0]
                    .into_iter()
                    .enumerate()
                {
                    w.set(table, s * 8 + lane, value);
                }
                for &(o, owner) in &owners {
                    for pg in 0..dense_pages as i64 {
                        if pg * page < klen {
                            let value = padded(history(k), history_width, pg / owner.pages, -1)?
                                + owner.offset
                                + PAIR_ROWS * (pg % owner.pages);
                            w.set(tables.cmp_lat[o], s * dense_pages + pg as usize, value);
                        }
                    }
                }
            }
        }
        if let Some((candidate_ratio, topk)) = model.candidate
            && candidate_ratio == ratio
        {
            visb(&mut w, tables.ix_visb);
            counts.cand = most > topk * 8;
            let sparse = !tables.ixc.is_empty() && cols.iter().all(|&c| vis[c] > model.kc);
            counts.sparse = sparse;
            if sparse {
                for (c, _) in vis.iter().enumerate() {
                    w.set(tables.ix_visc, c, if live(c) { model.kc } else { 0 });
                }
                let chunks = (model.kc / INDEX_KEYS) as usize;
                let total = tables.ixc.len() * tables.ix_slots;
                let records = cols.len() * chunks;
                if records > total {
                    return Err("a step's candidate launches exceed the table capacity".into());
                }
                let mut table = vec![[0i64; 8]; total];
                for row in &mut table {
                    row[0] = -1;
                }
                for (i, &c) in cols.iter().enumerate() {
                    for chunk in 0..chunks {
                        table[i * chunks + chunk] = [
                            0,
                            model.index_heads * c as i64,
                            model.kc - 1,
                            INDEX_KEYS * chunk as i64,
                            model.kc,
                            c as i64,
                            1,
                            0,
                        ];
                    }
                }
                counts.ixc = records.div_ceil(tables.ix_slots);
                for (j, &launch) in tables.ixc.iter().enumerate() {
                    for (s, row) in table[j * tables.ix_slots..(j + 1) * tables.ix_slots]
                        .iter()
                        .enumerate()
                    {
                        for (lane, &value) in row.iter().enumerate() {
                            w.set(launch, s * 8 + lane, value);
                        }
                    }
                }
            }
        }
        // each live column's HISTORY rows, per page of this ratio
        let per = (HISTORY_TOKENS / ratio / page) as usize;
        let blocks = tables.cmp_blocks[ri];
        for c in 0..t {
            if !live(c) {
                w.fill(blocks + c * model.pages * 4, model.pages, -1);
                continue;
            }
            let k = col_row[c] as usize;
            let hist = history(k);
            for i in 0..model.pages {
                let value = padded(hist, history_width, (i / per) as i64, -1)?;
                w.set(
                    blocks,
                    c * model.pages + i,
                    if value >= 0 {
                        value + PAIR_ROWS * (i % per) as i64
                    } else {
                        -1
                    },
                );
            }
        }
        // index launches: per query column, its keys in chunks of INDEX_KEYS
        let mut records: Vec<(usize, i64, i64, i64, i64)> = Vec::new();
        for k in 0..r_count {
            let (pos0, real) = (rows.pos0[k], rows.real[k]);
            let seen_all = (pos0 + real) / ratio;
            for b0 in (0..real).step_by(qb) {
                let q = pos0 + b0;
                let seen = ((q + qb as i64) / ratio).min(seen_all);
                let mut key = 0;
                while key < seen {
                    records.push((k, b0, q, key, seen_all));
                    key += INDEX_KEYS;
                }
            }
        }
        let launches = records.len().div_ceil(tables.ix_slots);
        if launches > tables.ix[ri].len() {
            return Err("a step's index launches exceed the table capacity".into());
        }
        counts.ix[ri] = launches;
        if records.is_empty() {
            continue;
        }
        let owners: Vec<&Owner> = model.owners.iter().filter(|o| o.ratio == ratio).collect();
        for j in 0..launches {
            let launch = tables.ix[ri][j];
            for s in 0..tables.ix_slots {
                let Some(&(k, b0, q, key, len)) = records.get(j * tables.ix_slots + s) else {
                    w.set(launch, s * 8, -1);
                    for lane in 1..8 {
                        w.set(launch, s * 8 + lane, 0);
                    }
                    for &pages in &tables.ix_owner[ri][j] {
                        w.fill(pages + s * LANES * 4, LANES, -1);
                    }
                    continue;
                };
                let col = rows.column[k] + b0;
                let values = [0, model.index_heads * col, q, key, len, col, ratio, 0];
                for (lane, value) in values.into_iter().enumerate() {
                    w.set(launch, s * 8 + lane, value);
                }
                let valid = (LANES as i64).min((len - key + page - 1) / page);
                for (owner, &pages) in owners.iter().zip(&tables.ix_owner[ri][j]) {
                    for lane in 0..LANES {
                        let p = key / page + lane as i64;
                        let value = if (lane as i64) < valid {
                            padded(history(k), history_width, p / owner.pages, -1)?
                                + owner.offset
                                + PAIR_ROWS * (p % owner.pages)
                                + PAGE_ROWS
                        } else {
                            -1
                        };
                        w.set(pages, s * LANES + lane, value);
                    }
                }
            }
        }
    }

    if with_tokens {
        // the staging, when the caller hands one: the executor that uploads it fills it (`fill_tokens`)
        fill_tokens(model, tables, host, rows, n, tokens, stage)?;
    } else if stage.is_some() {
        return Err("a staging fill needs the step's tokens".into());
    }
    Ok(counts)
}

/// `_fill_tokens`: the tables of a host copy that need the step's `n` tokens (None: the device copies the
/// previous step's samples), the tokens and their Engram rows.
///
/// `stage` (None: no Engram staging buffer is filled) copies each Engram layer's rows of this step out of
/// the rank's host shard into the pinned staging that `eg_gather` reads (`stage_engram`).
pub fn fill_tokens(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    n: usize,
    tokens: Option<&[i64]>,
    stage: Option<EngramStage<'_>>,
) -> Result<(), String> {
    rows.validate()?;
    let t = tables.t;
    if n == 0 || n > t {
        return Err(format!("{n} tokens for a step of {t} columns"));
    }
    let stages = stage.is_some();
    let has_ids = model
        .engram
        .as_ref()
        .is_some_and(|_| !tables.engram_ids.is_empty());
    if stages && !has_ids {
        // A model with no Engram layer (or with fewer of them than the staging names) hashes nothing on the
        // host, so it has nothing to stage: `Ds41Executor::fill_with` hands a staging only to a shape whose
        // tables carry host ids, and this refuses the alternative rather than leaving a pinned copy that the
        // step's upload would move stale rows from.
        return Err("a step with Engram staging must hash its ids on the host".into());
    }
    let mut w = words(host, tables.nbytes)?;
    if let Some(tokens) = tokens {
        if tokens.len() < n {
            return Err(format!("{} tokens for {n} positions", tokens.len()));
        }
        for (c, &token) in tokens[..n].iter().enumerate() {
            w.set(tables.tok, c, token);
        }
    }
    if let Some(engram) = &model.engram
        && !tables.engram_ids.is_empty()
        && tokens.is_some()
        && stage.is_none()
    {
        // Tokens to hash, tables that carry the ids, and no copy to stage the rows in: the step's
        // gather would read zeros (or another step's rows). This is the shape of the bug that made a
        // DSpark verify step drop its Engram memory, refused where it starts rather than at the pass.
        return Err("a step that hashes its Engram ids must stage their rows".into());
    }
    if let Some(engram) = &model.engram
        && !tables.engram_ids.is_empty()
    {
        let tokens = tokens.ok_or("a step that hashes on the host needs its tokens")?;
        let ids = engram_ids(engram, rows, tokens, t, model.marker)?;
        let width = (engram.n - 1) * engram.heads;
        for &(table, e) in &tables.engram_ids {
            for c in 0..t {
                for j in 0..width {
                    w.set(
                        table,
                        c * width + j,
                        ids[(c * engram.layers + e) * width + j],
                    );
                }
            }
        }
        if let Some(mut stage) = stage {
            stage.fill(&ids, &tables.engram_ids, engram.layers, width, t)?;
        }
    }
    media_table(model, tables, &mut w, rows)?;
    Ok(())
}

/// The bytes of one Engram row record: 256 bias-7 FP8 bytes and the f32 row scale.
pub const ENGRAM_RECORD: usize = 260;
/// The FP8 bytes of one record: one row of the gather's `eg_table` `(256, J*T)`.
pub const ENGRAM_FP8: usize = 256;

/// The pinned staging buffers of one step's Engram layers, and the host shards they are filled from.
///
/// One entry per Engram layer, in `Tables.engram_ids` order (the checkpoint's Engram layer order). Each
/// destination is `J * T * ENGRAM_RECORD` bytes in two contiguous regions (`stage_engram`), because
/// `Op::Upload` moves one contiguous run and the card's two tensors are not interleaved: `engram_uploads` is
/// the two runs, and they tile the destination exactly.
pub struct EngramStage<'a> {
    /// per Engram layer, in `engram_layer_ids` order: the rank's shard bytes
    pub stores: Vec<&'a [u8]>,
    /// per Engram layer: (row0, rows)
    pub shards: Vec<(usize, usize)>,
    /// per Engram layer: the pinned staging to fill, J * T * ENGRAM_RECORD bytes
    pub dests: Vec<&'a mut [u8]>,
}

impl EngramStage<'_> {
    /// Fill every layer's staging from this step's `ids` (the flat `engram_ids` layout: column `c`'s ids
    /// of layer `e` at `(c * layers + e) * width + j`), reading `host`'s `t * width` ids per layer as the
    /// staging's `t * J + j` rows. `width` is `J`, so no id is copied to a second place or moved.
    ///
    /// `host_ids` is `Tables.engram_ids`: one `(ids table, Engram layer index)` per Engram layer **this
    /// step hashes on the host**, so it is the count the staging is checked against. Every step hashes there
    /// now, so a step with Engram layers has all of them; a model built with fewer layers than the
    /// checkpoint has (or none at all) has fewer, and staging those layers is refused here rather than
    /// bound to a buffer nothing would fill.
    fn fill(
        &mut self,
        ids: &[i64],
        host_ids: &[(usize, usize)],
        layers: usize,
        width: usize,
        t: usize,
    ) -> Result<(), String> {
        if self.stores.len() != self.shards.len() || self.stores.len() != self.dests.len() {
            return Err(format!(
                "{} Engram stores, {} shards and {} staging buffers",
                self.stores.len(),
                self.shards.len(),
                self.dests.len()
            ));
        }
        if self.stores.len() != host_ids.len() {
            return Err(format!(
                "{} Engram staging buffers for a step that hashes {} layers",
                self.stores.len(),
                host_ids.len()
            ));
        }
        if width == 0 || t == 0 {
            return Err("an Engram step stages no ids: its width or its columns are 0".into());
        }
        let want = t * width * ENGRAM_RECORD;
        for (n, dest) in self.dests.iter().enumerate() {
            if dest.len() != want {
                return Err(format!(
                    "Engram staging {n} holds {} bytes, not the step's {want}",
                    dest.len()
                ));
            }
        }
        let spans: Vec<(usize, usize)> = self
            .dests
            .iter()
            .map(|dest| (dest.as_ptr() as usize, dest.len()))
            .collect();
        overlapping(&spans)?;
        let mut scratch = vec![0i64; t * width];
        for (n, (&store, &(row0, rows))) in self.stores.iter().zip(&self.shards).enumerate() {
            let e = host_ids[n].1;
            for (c, chunk) in scratch.chunks_exact_mut(width).enumerate() {
                let at = (c * layers + e) * width;
                chunk.copy_from_slice(&ids[at..at + width]);
            }
            stage_engram(store, row0, rows, &scratch, self.dests[n])?;
        }
        Ok(())
    }
}

/// Refuse a staging list in which two entries share bytes: the plan allows **one** table pair per layer, and
/// two pairs that overlap let a layer read another layer's stale row. Two disjoint slices of one buffer are
/// fine (`(at, len)` ranges that do not meet), so this compares ranges, not pointers.
fn overlapping(spans: &[(usize, usize)]) -> Result<(), String> {
    let mut spans = spans.to_vec();
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[0].0 + pair[0].1 > pair[1].0 {
            return Err("two Engram staging buffers overlap: one table pair per layer".into());
        }
    }
    Ok(())
}

/// The two contiguous regions of one staging buffer of `rows` staged rows, as `(offset, bytes)` pairs: the FP8
/// bytes of the gather's `eg_table` `(256, rows)` first, then its `eg_rs` `(rows,)` f32 row scales.
///
/// Two regions and not one 260-byte record stride, because `Op::Upload` moves one contiguous run
/// (`rg_h2d_async` in `synapse/native/runtime.cpp`) and the card's two tensors are the two halves of the
/// record: an interleaved staging would need a gather the op cannot express. The regions tile the buffer
/// with no gap and no overlap, and their bytes are `rows * ENGRAM_RECORD` together.
pub fn engram_uploads(rows: usize) -> [(usize, usize); 2] {
    let table = rows * ENGRAM_FP8;
    [(0, table), (table, rows * 4)]
}

/// Stage a step's Engram rows for `eg_gather`: `ids.len()` rows copied from the rank's host shard, zeros where
/// an id falls outside it. Staged row `t * J + j` is column `t`'s head `j`, the kernel's index space: its 256
/// FP8 bytes at `t * J + j` of the first region and its f32 scale at `t * J + j` of the second
/// (`engram_uploads`).
pub fn stage_engram(
    store: &[u8],
    row0: usize,
    rows: usize,
    ids: &[i64],
    dest: &mut [u8],
) -> Result<(), String> {
    let n = ids.len();
    if n * ENGRAM_RECORD != dest.len() {
        return Err(format!(
            "{n} Engram ids need {} bytes, not {}",
            n * ENGRAM_RECORD,
            dest.len()
        ));
    }
    if store.len() != rows * ENGRAM_RECORD {
        return Err(format!(
            "an Engram shard of {rows} rows holds {} bytes, not {}",
            store.len(),
            rows * ENGRAM_RECORD
        ));
    }
    let [(t0, tb), (s0, _)] = engram_uploads(n);
    let (tables, scales) = dest.split_at_mut(s0);
    debug_assert_eq!(tables.len(), t0 + tb);
    for (k, &id) in ids.iter().enumerate() {
        let table = &mut tables[k * ENGRAM_FP8..(k + 1) * ENGRAM_FP8];
        let scale = &mut scales[k * 4..(k + 1) * 4];
        let inside = usize::try_from(id)
            .ok()
            .filter(|&id| id >= row0 && id < row0 + rows);
        match inside {
            Some(id) => {
                let at = (id - row0) * ENGRAM_RECORD;
                table.copy_from_slice(&store[at..at + ENGRAM_FP8]);
                scale.copy_from_slice(&store[at + ENGRAM_FP8..at + ENGRAM_RECORD]);
            }
            // outside this rank's eighth: zero, so the rank sum stays the full lookup
            None => {
                table.fill(0);
                scale.fill(0);
            }
        }
    }
    Ok(())
}

/// Write a step's media table (`vit.vmeta`, the merge kernel's input): one (span start as a step
/// column, aligned height, aligned width, aligner row base) group per image of `model.media`
/// **whose own plan row is a row of `rows`** and whose span reaches it, in prompt order, then the
/// (0, -1, 0, 0) marker group the merge stops at.
///
/// The whole span decides a hit, not just its first column: a span that crosses a prefill chunk
/// boundary merges from the chunk it started in too, and the chunk it continues in gets a negative
/// start (vit_merge.c). Story 04 lists every reaching image, so a row with two image spans merges
/// both; story 02 wrote only the first.
///
/// The row is the whole point (story 19). `fill` runs one row of a prefill step at a time
/// (`crates/resin-py/src/gaudi_ds41.rs::prefill_row`), and two requests of the same prompt length
/// start at the same position, so a listing that only asked "does this span reach these columns"
/// listed the other request's image on every row, the merge took the first span holding a column,
/// and every row of the step merged the first row's image. An image belongs to the row the runner
/// numbered it with (``Model.media``'s fifth word), and only that row's fill may list it.
fn media_table(
    model: &Model,
    tables: &Tables,
    w: &mut Words<'_>,
    rows: &Rows<'_>,
) -> Result<(), String> {
    if model.marker <= 0 || tables.vmeta == usize::MAX {
        return Ok(());
    }
    let mut live: Vec<[i64; 4]> = Vec::new();
    for &(start, h, w_, base, own) in &model.media {
        let span = h * (w_ + 1) + 2;
        for k in 0..rows.len() {
            let (column, pos0, real) = (rows.column[k], rows.pos0[k], rows.real[k]);
            // `own` is the plan row the runner numbered the image with, reduced by `media_row` to
            // the step column a fill of that one row is handed: `prefill_row` pushes `column: 0`,
            // so a chunk of any plan row says "row 0" and every other row's images are
            // `MEDIA_ROW_NONE`. A fill that sees the whole step at once (the decode shape, and
            // every test here) numbers its images with their own step column instead, which a
            // multi-row step has 0 too, so the test holds for both.
            if own as u64 != column as u64 {
                continue;
            }
            if start < pos0 + real && start + span > pos0 {
                live.push([column + start - pos0, h, w_, base]);
                break;
            }
        }
    }
    if live.len() > VMETA_MAX {
        // Past the table's room an image cannot be listed, so its span keeps its raw marker
        // embedding. Refusing the step would be worse: an error from a fill is a runner error after
        // the Engine accepted the request, which ends the inference actor and the server (story 14,
        // goals/vision-tower/reports/story-validation-map.md). A cap belongs at admission, where a
        // later story can put it.
        live.truncate(VMETA_MAX);
    }
    // the merge stops at a group whose height is <= 0, so a stale word beyond the marker cannot
    // start a span
    for (i, image) in live.iter().enumerate() {
        for (j, &x) in image.iter().enumerate() {
            w.set(tables.vmeta, 4 * i + j, x);
        }
    }
    for (i, &x) in [0i64, -1, 0, 0].iter().enumerate() {
        w.set(tables.vmeta, 4 * live.len() + i, x);
    }
    Ok(())
}

/// A DSpark draft step's settings: the drafted block, its noise token, and the drafter's stages (the last layers
/// of `layer_rows`).
#[derive(Clone, Copy, Debug)]
pub struct Draft {
    pub block: usize,
    pub noise: i64,
    pub stages: usize,
}

/// Which decode steps draft (DSpark): with drafting on, a step of up to `rows` rows verifies each row's anchor
/// and `tokens` drafts, and the Engine leases `tokens` positions past each row's token. Other steps, and every
/// step while drafting is off, decode one token a row and lease no lookahead.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Drafting {
    /// the drafts a speculative step verifies (0: no DSpark)
    pub tokens: i64,
    /// the most rows a speculative step takes
    pub rows: usize,
    /// the runner's switch
    pub on: bool,
    /// a follower rank: the driver's decision for the call it replays (it decides for every rank)
    pub decided: Option<bool>,
}

impl Drafting {
    /// Whether a decode step of `rows` rows drafts.
    pub fn drafts(&self, rows: usize) -> bool {
        self.decided
            .unwrap_or(self.on && self.tokens > 0 && rows <= self.rows)
    }

    /// The positions the Engine leases past a decode row's token in a step of `rows` rows.
    pub fn lookahead(&self, rows: usize) -> i64 {
        if self.drafts(rows) { self.tokens } else { 0 }
    }
}

/// `_fill_draft`: a draft step's tables. Row b's block is in columns b block .. b block + block - 1 at positions
/// pos0 .. (their RoPE), each column's window slot over the stages' pages of the target's last positions before
/// pos0 (the block's own keys are not stored), and the block keys' columns and slots. `anchors`: each row's
/// anchor token (at its pos0).
pub fn fill_draft(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    anchors: &[i64],
    draft: Draft,
    cs_all: [&[f32]; 2],
) -> Result<(), String> {
    rows.validate()?;
    let (bidx, lslots, anchor) = tables.draft.ok_or("this shape has no draft tables")?;
    let (t, k, b) = (tables.t, draft.block, rows.len());
    let n = b * k;
    if n > t || anchors.len() != b || draft.stages > tables.lat.len() {
        return Err(format!("{b} rows of {k} drafts for a step of {t} columns"));
    }
    if host.len() < tables.nbytes || !tables.nbytes.is_multiple_of(4) {
        return Err("the host copy is too small or misaligned".into());
    }
    host[..tables.nbytes].fill(0);
    let mut w = words(host, tables.nbytes)?;
    let page = PAGE_TOKENS;
    let sliding = model.sliding_window;
    let mut pos = vec![0i64; t];
    for c in 0..n {
        let (r, i) = (c / k, c % k);
        w.set(tables.tok, c, if i == 0 { anchors[r] } else { draft.noise });
        pos[c] = rows.pos0[r] + i as i64;
    }
    w.set(tables.meta, 0, rows.pos0[0]);
    w.set(tables.meta, 1, n as i64);
    for r in 0..2 {
        for (column, &position) in pos.iter().enumerate() {
            let cs = rope(cs_all[r], position)?;
            for (lane, &value) in cs.iter().enumerate() {
                w.set_f32(tables.cs[r], column * ROPE + lane, value);
                w.set_f32(
                    tables.cs_inv[r],
                    column * ROPE + lane,
                    if lane < 64 { value } else { -value },
                );
            }
        }
    }
    let pages = tables.win_pages;
    for s in 0..tables.win_slots {
        w.set(tables.slots, s * 8, -1);
    }
    let mut lat0 = vec![-1i64; tables.win_slots * pages];
    for c in 0..n {
        let r = c / k;
        let start = rows.pos0[r];
        // every column's window ends at the position before its anchor
        let q = start - 1;
        let key0 = (q - (sliding - 1)).max(0) / page * page;
        let values = [0, model.heads * c as i64, q, key0, start, 0, 0, sliding];
        for (lane, value) in values.into_iter().enumerate() {
            w.set(tables.slots, c * 8 + lane, value);
        }
        let window = Rows::part(rows.window, rows.window_indptr, r);
        let first = rows.window_first[r];
        for p in 0..pages {
            let idx = key0 / page + p as i64 - first;
            if q >= 0 && idx >= 0 && (idx as usize) < window.len() && idx + first <= q / page {
                lat0[c * pages + p] = window[idx as usize];
            }
        }
    }
    for &table in &tables.lat {
        w.fill(table, tables.win_slots * pages, -1);
    }
    for &table in &tables.rows {
        w.fill(table, t * 8, -1); // nothing stored
    }
    let layers = tables.lat.len();
    for (&table, &offset) in tables.lat[layers - draft.stages..]
        .iter()
        .zip(&model.layer_rows[layers - draft.stages..])
    {
        for (index, &value) in lat0.iter().enumerate() {
            w.set(table, index, if value >= 0 { value + offset } else { -1 });
        }
    }
    for c in 0..n {
        for j in 0..k {
            w.set(bidx, c * k + j, ((c / k) * k + j) as i64);
        }
    }
    for s in 0..t {
        w.set(lslots, s * 8, -1);
    }
    for c in 0..n {
        let values = [
            0,
            model.heads * c as i64,
            k as i64,
            0,
            k as i64,
            c as i64,
            0,
            0,
        ];
        for (lane, value) in values.into_iter().enumerate() {
            w.set(lslots, c * 8 + lane, value);
        }
    }
    for (r, &token) in anchors.iter().enumerate() {
        w.set(anchor, r, token);
    }
    Ok(())
}

/// `_engram_ids`: every column's hash ids, (t, layers, (n - 1) heads) (padding columns: row 0). Each column hashes
/// its token and the n - 1 before it (a row's `before`, then its own tokens), newest first, `pad_id` before
/// the sequence's start.
fn engram_ids(
    engram: &Engram,
    rows: &Rows<'_>,
    tokens: &[i64],
    t: usize,
    marker: i64,
) -> Result<Vec<i64>, String> {
    let (n, heads, layers) = (engram.n, engram.heads, engram.layers);
    let width = (n - 1) * heads;
    let mut out = vec![0i64; t * layers * width];
    let compressed = |token: i64| {
        if marker > 0 && token == marker {
            return Ok(engram.pad_id); // an image column takes no part in an n-gram
        }
        usize::try_from(token)
            .ok()
            .and_then(|token| engram.token_map.get(token))
            .copied()
            .ok_or_else(|| format!("token {token} is outside the Engram map"))
    };
    let mut window = vec![0i64; n];
    for k in 0..rows.len() {
        let (column, pos0, real) = (rows.column[k] as usize, rows.pos0[k], rows.real[k] as usize);
        if tokens.len() < column + real {
            return Err(format!(
                "{} tokens for columns up to {}",
                tokens.len(),
                column + real
            ));
        }
        let before = Rows::part(rows.before, rows.before_indptr, k);
        let seq = |at: i64| -> i64 {
            let at = at.max(0) as usize;
            if at < before.len() {
                before[at]
            } else {
                tokens[column + at - before.len()]
            }
        };
        for j in 0..real {
            for (back, slot) in window.iter_mut().enumerate() {
                *slot = if pos0 + (j as i64) < back as i64 {
                    engram.pad_id
                } else {
                    compressed(seq(before.len() as i64 + j as i64 - back as i64))?
                };
            }
            let c = column + j;
            for e in 0..layers {
                let multipliers = &engram.multipliers[e * n..(e + 1) * n];
                let mut rolling = window[0].wrapping_mul(multipliers[0]);
                for i in 1..n {
                    rolling ^= window[i].wrapping_mul(multipliers[i]);
                    for head in 0..heads {
                        let prime = engram.primes[(e * (n - 1) + i - 1) * heads + head];
                        let lane = (i - 1) * heads + head;
                        out[(c * layers + e) * width + lane] =
                            rolling.rem_euclid(prime) + engram.offsets[e * width + lane];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Whether a prefill row runs with bounded replay, the layers after the cut only on the prompt's positions from
/// `floor` on: with a cut and a replay span, when the prompt is longer than the span, and when the row scores no prompt
/// logprobs (a scored row needs every layer at every position, so it runs whole). The choice is the row's own, not its
/// step's: every chunk of a prompt must make the same one, because a chunk that runs whole after replayed chunks reads
/// windows of the layers after the cut that those chunks did not write.
pub fn replays(cut: bool, replay: i64, floor: i64, scored: bool) -> bool {
    cut && replay > 0 && floor > 0 && !scored
}

/// Whether each shape's Engram staging is fresh: the executor notes the copy a fill was handed,
/// and the pass that launches the shape's program consumes it. A shape whose program gathers the
/// staging must pass with it fresh, or the gather reads zeros (or another step's rows). This is the
/// state `Ds41Executor::pass` guards with, and it lives here so a host test can drive it.
#[derive(Default)]
pub struct EngramStaging {
    shapes: std::collections::HashSet<(usize, bool)>,
    fresh: std::collections::HashSet<(usize, bool)>,
}

impl EngramStaging {
    /// Register a shape whose step program gathers its Engram staging.
    pub fn register(&mut self, shape: (usize, bool)) {
        self.shapes.insert(shape);
    }

    /// The copy a fill was handed: `false` when the fill took no staging, which is the bug this
    /// guards (a verify step that filled its tokens with `None`).
    pub fn filled(&mut self, shape: (usize, bool), handed: bool) {
        if handed {
            self.fresh.insert(shape);
        } else {
            self.fresh.remove(&shape);
        }
    }

    /// Consume a shape's freshness at its pass, refusing a step that staged nothing.
    pub fn pass(&mut self, name: &str, shape: (usize, bool)) -> Result<(), String> {
        if !self.shapes.contains(&shape) {
            return Ok(());
        }
        if self.fresh.remove(&shape) {
            Ok(())
        } else {
            Err(format!(
                "the {name} step of shape {shape:?} has Engram staging but staged nothing"
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexing_follows_numpy() {
        // a padded row: negative indices count from the padded end; past the row's values, the padding
        assert_eq!(padded(&[5, 6], 4, 1, -1), Ok(6));
        assert_eq!(padded(&[5, 6], 4, 3, -1), Ok(-1));
        assert_eq!(padded(&[5, 6], 4, -3, -1), Ok(6));
        assert!(padded(&[5, 6], 4, 4, -1).is_err());
        // a row's own values: negative indices count from its own end
        assert_eq!(own(&[5, 6, 7], -1), Ok(7));
        assert!(own(&[5, 6, 7], 3).is_err());
    }

    #[test]
    fn a_staged_record_is_the_fp8_row_then_its_scale() {
        // the record stride the staging and the store share: 256 bias-7 bytes, then one f32 row scale
        assert_eq!(ENGRAM_RECORD, 256 + 4);
        assert_eq!(ENGRAM_FP8, 256);
    }

    #[test]
    fn the_two_uploads_tile_the_staging_exactly() {
        // the staged buffer is two contiguous regions and not one 260-byte stride, because an upload moves one
        // contiguous run: `J * T` FP8 bytes of `eg_table` first, then `J * T` f32 scales of `eg_rs`
        for rows in [0usize, 1, 3, 24, 24 * 64, 24 * 2048] {
            let [(t0, tb), (s0, sb)] = engram_uploads(rows);
            assert_eq!(t0, 0);
            assert_eq!(tb, rows * ENGRAM_FP8);
            assert_eq!(s0, tb, "no gap and no overlap after the table region");
            assert_eq!(sb, rows * 4);
            assert_eq!(
                tb + sb,
                rows * ENGRAM_RECORD,
                "the whole staging, and no more"
            );
        }
        // the two card tensors are exactly those two runs
        let rows = 24 * 64;
        let [(_, tb), (_, sb)] = engram_uploads(rows);
        assert_eq!(tb, 256 * 24 * 64);
        assert_eq!(sb, 4 * 24 * 64);
    }

    fn engram_shard(rows: usize) -> Vec<u8> {
        // a shard whose record `r` is 260 distinct bytes, so a copied record is recognizable and a
        // zeroed one cannot be mistaken for it
        (0..rows * ENGRAM_RECORD)
            .map(|i| ((i / ENGRAM_RECORD * 7 + i % 251) % 255) as u8 + 1)
            .collect()
    }

    fn record_of(store: &[u8], r: usize) -> &[u8] {
        &store[r * ENGRAM_RECORD..(r + 1) * ENGRAM_RECORD]
    }

    /// Staged row `k` of `n` read back out of the two regions, as its store record is laid out.
    fn staged_row(dest: &[u8], n: usize, k: usize) -> [u8; ENGRAM_RECORD] {
        let [(t0, _), (s0, _)] = engram_uploads(n);
        let mut record = [0u8; ENGRAM_RECORD];
        record[..ENGRAM_FP8].copy_from_slice(&dest[t0 + k * ENGRAM_FP8..t0 + (k + 1) * ENGRAM_FP8]);
        record[ENGRAM_FP8..].copy_from_slice(&dest[s0 + k * 4..s0 + k * 4 + 4]);
        record
    }

    #[test]
    fn an_in_shard_id_stages_its_store_record() {
        let (row0, rows, ids) = (100usize, 8usize, [100i64, 107, 103]);
        let store = engram_shard(rows);
        let mut dest = vec![0xAAu8; ids.len() * ENGRAM_RECORD];
        stage_engram(&store, row0, rows, &ids, &mut dest).unwrap();
        assert_eq!(staged_row(&dest, ids.len(), 0), record_of(&store, 0));
        assert_eq!(staged_row(&dest, ids.len(), 1), record_of(&store, 7));
        assert_eq!(staged_row(&dest, ids.len(), 2), record_of(&store, 3));
        // the staged order is the ids' own: row `k` of the staging is id `k`'s record
        let [(t0, _), (s0, _)] = engram_uploads(ids.len());
        for (k, &id) in ids.iter().enumerate() {
            let want = record_of(&store, (id - row0 as i64) as usize);
            let fp8 = &dest[t0 + k * ENGRAM_FP8..t0 + (k + 1) * ENGRAM_FP8];
            assert_eq!(fp8, &want[..ENGRAM_FP8], "row {k} FP8 bytes");
            assert_eq!(
                &dest[s0 + k * 4..s0 + k * 4 + 4],
                &want[ENGRAM_FP8..],
                "row {k} scale"
            );
        }
    }

    #[test]
    fn an_id_below_the_shard_stages_zeros() {
        let store = engram_shard(4);
        let mut dest = vec![0xAAu8; ENGRAM_RECORD];
        stage_engram(&store, 100, 4, &[99], &mut dest).unwrap();
        assert_eq!(dest, vec![0u8; ENGRAM_RECORD]);
    }

    #[test]
    fn an_id_above_the_shard_stages_zeros() {
        let store = engram_shard(4);
        for id in [104i64, 105, 10_000] {
            let mut dest = vec![0xAAu8; ENGRAM_RECORD];
            stage_engram(&store, 100, 4, &[id], &mut dest).unwrap();
            assert_eq!(dest, vec![0u8; ENGRAM_RECORD], "id {id}");
        }
    }

    #[test]
    fn a_negative_id_stages_zeros() {
        let store = engram_shard(4);
        let mut dest = vec![0xAAu8; 2 * ENGRAM_RECORD];
        stage_engram(&store, 100, 4, &[-1, -1000], &mut dest).unwrap();
        assert_eq!(dest, vec![0u8; 2 * ENGRAM_RECORD]);
    }

    #[test]
    fn the_mixed_case_keeps_each_row_in_its_place() {
        // a step that hits the shard, misses below and above it: every staged row is its own
        let store = engram_shard(3);
        let ids = [101i64, 0, 102, -5, 103, 200];
        let mut dest = vec![0xAAu8; ids.len() * ENGRAM_RECORD];
        stage_engram(&store, 100, 3, &ids, &mut dest).unwrap();
        for (k, &id) in ids.iter().enumerate() {
            let got = staged_row(&dest, ids.len(), k);
            if (100..103).contains(&id) {
                assert_eq!(got, *record_of(&store, (id - 100) as usize), "id {id}");
            } else {
                assert_eq!(got, [0u8; ENGRAM_RECORD], "id {id}");
            }
        }
    }

    #[test]
    fn a_length_mismatch_is_refused() {
        let store = engram_shard(2);
        let mut short = vec![0u8; ENGRAM_RECORD];
        let error = stage_engram(&store, 0, 2, &[0, 1], &mut short).unwrap_err();
        assert!(error.contains("Engram ids"), "{error}");
        let mut long = vec![0u8; 3 * ENGRAM_RECORD];
        assert!(stage_engram(&store, 0, 2, &[0], &mut long).is_err());
    }

    #[test]
    fn a_store_that_does_not_match_its_extent_is_refused() {
        let store = engram_shard(2);
        let mut dest = vec![0u8; ENGRAM_RECORD];
        // the stated row count is short of the bytes, and long of them
        assert!(stage_engram(&store, 0, 1, &[0], &mut dest).is_err());
        assert!(stage_engram(&store, 0, 3, &[0], &mut dest).is_err());
        assert!(stage_engram(&[], 0, 1, &[0], &mut dest).is_err());
    }

    #[test]
    fn the_stage_names_one_store_and_one_dest_per_layer() {
        let store = engram_shard(4);
        let mut a = vec![0u8; 4 * ENGRAM_RECORD];
        let mut b = vec![0u8; 4 * ENGRAM_RECORD];
        // the flat `engram_ids` layout: column c's ids of layer e at `(c * layers + e) * width + j`. Layer 0
        // stages rows 0..4 of the shard and layer 1 stages 2, 3, 0, 1, so each layer's own ids reach its own
        // staging, in the `t * J + j` order, and no id is recomputed or shared between the layers.
        let ids = [100i64, 101, 102, 103, 102, 103, 100, 101];
        let mut ok = EngramStage {
            stores: vec![&store, &store],
            shards: vec![(100, 4), (100, 4)],
            dests: vec![&mut a, &mut b],
        };
        assert!(ok.fill(&ids, &[(0, 0), (0, 1)], 2, 2, 2).is_ok());
        for (k, want) in [0usize, 1, 2, 3].into_iter().enumerate() {
            assert_eq!(
                staged_row(&a, 4, k),
                *record_of(&store, want),
                "layer 0 row {k}"
            );
        }
        for (k, want) in [2usize, 3, 0, 1].into_iter().enumerate() {
            assert_eq!(
                staged_row(&b, 4, k),
                *record_of(&store, want),
                "layer 1 row {k}"
            );
        }
        let (mut a2, mut b2) = (vec![0u8; 4 * ENGRAM_RECORD], vec![0u8; 4 * ENGRAM_RECORD]);
        // one store, two shard extents
        let mut counts: EngramStage = EngramStage {
            stores: vec![&store],
            shards: vec![],
            dests: vec![&mut b2],
        };
        let error = counts.fill(&[0i64; 4], &[(0, 0)], 2, 2, 2).unwrap_err();
        assert!(error.contains("Engram stores"), "{error}");
        drop(counts);
        // every dest, but a step that hashes one layer
        let mut extra: EngramStage = EngramStage {
            stores: vec![&store, &store],
            shards: vec![(0, 4), (0, 4)],
            dests: vec![&mut a2, &mut b2],
        };
        let error = extra.fill(&[0i64; 4], &[(0, 0)], 2, 2, 2).unwrap_err();
        assert!(error.contains("hashes 1 layers"), "{error}");
        // a dest of the wrong size
        let mut small = vec![0u8; ENGRAM_RECORD];
        let mut short: EngramStage = EngramStage {
            stores: vec![&store],
            shards: vec![(0, 4)],
            dests: vec![&mut small],
        };
        let error = short.fill(&[0i64; 4], &[(0, 0)], 2, 2, 2).unwrap_err();
        assert!(error.contains("staging 0 holds"), "{error}");
    }

    #[test]
    fn a_step_without_host_ids_stages_nothing() {
        // a model with no Engram layer has no `engram_ids` table, so it has no ids to stage: handing it
        // staging is a wiring bug, and it is refused before anything is written
        let engram = Engram {
            token_map: vec![0, 1],
            pad_id: 0,
            multipliers: vec![1; 2],
            n: 2,
            heads: 1,
            layers: 1,
            primes: vec![3],
            offsets: vec![0],
        };
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: Some(engram),
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
            marker: 0,
            media: Vec::new(),
        };
        let tables = Tables {
            t: 1,
            nbytes: 1024,
            ..Tables::default()
        };
        let one = [0i64];
        let rows = Rows {
            column: &one,
            pos0: &one,
            real: &[1],
            window_first: &one,
            window_indptr: &[0, 0],
            window: &[],
            window_ids: &[],
            history_indptr: &[0, 0],
            history: &[],
            before_indptr: &[0, 0],
            before: &[],
        };
        let mut host = vec![0u8; 1024];
        assert!(fill_tokens(&model, &tables, &mut host, &rows, 1, Some(&one), None).is_ok());
        let empty = EngramStage {
            stores: vec![],
            shards: vec![],
            dests: vec![],
        };
        let error = fill_tokens(
            &model,
            &tables,
            &mut host,
            &rows,
            1,
            Some(&one),
            Some(empty),
        )
        .unwrap_err();
        assert!(error.contains("hash its ids on the host"), "{error}");
        // and a staging whose ids are empty is refused by the width guard, not by the record copy
        let mut no_ids = [0u8; 256];
        let mut staging = EngramStage {
            stores: vec![],
            shards: vec![],
            dests: vec![&mut no_ids],
        };
        assert!(staging.fill(&[], &[], 0, 0, 1).is_err());
    }

    #[test]
    fn a_token_fill_that_hashes_ids_must_stage_them() {
        // The DSpark verify step's own bug: tokens to hash and ids tables, with no copy for the rows.
        let engram = Engram {
            token_map: vec![0, 1],
            pad_id: 0,
            multipliers: vec![1; 2],
            n: 2,
            heads: 1,
            layers: 1,
            primes: vec![3],
            offsets: vec![0],
        };
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: Some(engram),
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
            marker: 0,
            media: Vec::new(),
        };
        let tables = Tables {
            t: 1,
            nbytes: 4096,
            tok: 0,
            engram_ids: vec![(2048, 0)],
            ..Tables::default()
        };
        let one = [0i64];
        let rows = Rows {
            column: &one,
            pos0: &one,
            real: &[1],
            window_first: &one,
            window_indptr: &[0, 0],
            window: &[],
            window_ids: &[],
            history_indptr: &[0, 0],
            history: &[],
            before_indptr: &[0, 0],
            before: &[],
        };
        let mut host = vec![0u8; tables.nbytes];
        let error =
            fill_tokens(&model, &tables, &mut host, &rows, 1, Some(&one), None).unwrap_err();
        assert_eq!(
            error,
            "a step that hashes its Engram ids must stage their rows"
        );
        // a copy to put the rows in is enough
        let store = engram_shard(8);
        let mut dest = vec![0u8; ENGRAM_RECORD];
        let stage = EngramStage {
            stores: vec![&store],
            shards: vec![(0, 8)],
            dests: vec![&mut dest],
        };
        assert!(
            fill_tokens(
                &model,
                &tables,
                &mut host,
                &rows,
                1,
                Some(&one),
                Some(stage)
            )
            .is_ok()
        );
    }

    #[test]
    fn a_pass_whose_shape_staged_nothing_is_refused() {
        // The DSpark verify step filled its tokens with `stage: None`, so its gather read zeros. The
        // guard is a state machine, not a card run: a shape whose program gathers the staging must pass
        // with a copy this step's fill was handed.
        let mut staging = EngramStaging::default();
        staging.register((4, false));
        // the fix: the token fill was handed a copy
        staging.filled((4, false), true);
        assert!(staging.pass("verify", (4, false)).is_ok());
        // freshness is consumed: a second pass without a fill is the same bug
        let error = staging.pass("verify", (4, false)).unwrap_err();
        assert_eq!(
            error,
            "the verify step of shape (4, false) has Engram staging but staged nothing"
        );
        // the bug: the fill took `None`
        staging.filled((4, false), false);
        assert!(staging.pass("verify", (4, false)).is_err());
        // a shape with no staging has nothing to stage
        staging.filled((1, false), false);
        assert!(staging.pass("decode", (1, false)).is_ok());
    }

    #[test]
    fn fill_tokens_stages_the_rows_a_verify_step_reads() {
        // The DSpark verify step knows its tokens only after the drafts come back, so its tokens are
        // filled by `fill_tokens` rather than `fill`. That path must stage the Engram rows too: the
        // step's program uploads them and its gather reads them, and a step that stages nothing reads
        // zeros. This is the shape of a verify row: one row, four columns, its history before it.
        let engram = Engram {
            token_map: vec![0, 1],
            pad_id: 0,
            multipliers: vec![1; 2],
            n: 2,
            heads: 1,
            layers: 1,
            primes: vec![3],
            offsets: vec![0],
        };
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: Some(engram.clone()),
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
            marker: 0,
            media: Vec::new(),
        };
        let tables = Tables {
            t: 4,
            nbytes: 4096,
            tok: 0,
            engram_ids: vec![(2048, 0)],
            ..Tables::default()
        };
        let before = [0i64, 1];
        let rows = Rows {
            column: &[0],
            pos0: &[4],
            real: &[4],
            window_first: &[0],
            window_indptr: &[0, 0],
            window: &[],
            window_ids: &[],
            history_indptr: &[0, 0],
            history: &[],
            before_indptr: &[0, 2],
            before: &before,
        };
        let tokens = [1i64, 0, 1, 0];
        let ids = engram_ids(&engram, &rows, &tokens, 4, 0).unwrap();
        let store = engram_shard(8);
        let mut dest = vec![0u8; 4 * ENGRAM_RECORD];
        let stage = EngramStage {
            stores: vec![&store],
            shards: vec![(0, 8)],
            dests: vec![&mut dest],
        };
        let mut host = vec![0u8; tables.nbytes];
        fill_tokens(
            &model,
            &tables,
            &mut host,
            &rows,
            4,
            Some(&tokens),
            Some(stage),
        )
        .unwrap();
        for (column, &id) in ids.iter().enumerate() {
            assert_eq!(
                staged_row(&dest, 4, column),
                *record_of(&store, id as usize),
                "column {column} id {id}"
            );
        }
    }

    #[test]
    fn one_table_pair_per_layer_means_no_overlap() {
        // the same destination listed twice, at its exact range and at a range inside it
        assert!(overlapping(&[(0x1000, 1040), (0x1000, 1040)]).is_err());
        assert!(overlapping(&[(0x1000, 1040), (0x1100, 1040)]).is_err());
        assert!(overlapping(&[(0x1100, 1040), (0x1000, 1040)]).is_err());
        // disjoint, in either order: two staging buffers, or two disjoint slices of one larger one
        assert!(overlapping(&[(0x1000, 1040), (0x1410, 1040)]).is_ok());
        assert!(overlapping(&[(0x2000, 1040), (0x1000, 1040), (0x1410, 1040)]).is_ok());
        // a buffer that ends exactly where the next begins does not overlap it
        assert!(overlapping(&[(0x1000, 260), (0x1104, 260)]).is_ok());
        // three entries, and only the second and third meet
        assert!(overlapping(&[(0x0, 260), (0x1104, 260), (0x1200, 260)]).is_err());
        assert!(overlapping(&[(0x0, 260)]).is_ok());
        assert!(overlapping(&[]).is_ok());
    }

    #[test]
    fn rows_must_delimit_their_parts() {
        let one = [0i64];
        let indptr = [0i64, 1];
        let values = [9i64];
        let rows = Rows {
            column: &one,
            pos0: &one,
            real: &[1],
            window_first: &one,
            window_indptr: &indptr,
            window: &values,
            window_ids: &values,
            history_indptr: &indptr,
            history: &values,
            before_indptr: &[0, 0],
            before: &[],
        };
        assert!(rows.validate().is_ok());
        let short = Rows {
            history_indptr: &[0, 2],
            ..rows
        };
        assert!(short.validate().is_err());
    }

    #[test]
    fn a_misaligned_or_short_host_copy_is_rejected() {
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,

            marker: 0,
            media: Vec::new(),
        };
        let tables = Tables {
            t: 1,
            ix_slots: 16,
            nbytes: 1024,
            ..Tables::default()
        };
        let one = [0i64];
        let rows = Rows {
            column: &one,
            pos0: &one,
            real: &[1],
            window_first: &one,
            window_indptr: &[0, 1],
            window: &[1],
            window_ids: &[1],
            history_indptr: &[0, 1],
            history: &[1],
            before_indptr: &[0, 0],
            before: &[],
        };
        let cs = vec![0f32; 128];
        let mut host = vec![0u8; 512];
        let error = fill(
            &model,
            &tables,
            &mut host,
            &rows,
            &[0],
            None,
            true,
            None,
            [&cs, &cs],
            None,
        );
        assert!(error.is_err());
    }

    #[test]
    fn drafts_only_on_narrow_steps_while_drafting_is_on() {
        let on = Drafting {
            tokens: 3,
            rows: 2,
            on: true,
            decided: None,
        };
        assert_eq!(
            (1..=4).map(|rows| on.lookahead(rows)).collect::<Vec<_>>(),
            [3, 3, 0, 0]
        );
        let off = Drafting { on: false, ..on };
        assert!((1..=64).all(|rows| !off.drafts(rows) && off.lookahead(rows) == 0));
        // a runner without DSpark never drafts
        let none = Drafting { tokens: 0, ..on };
        assert!(!none.drafts(1) && none.lookahead(1) == 0);
        // a follower takes the driver's decision, whatever its own switch says
        for decided in [false, true] {
            let follower = Drafting {
                on: !decided,
                decided: Some(decided),
                ..on
            };
            assert_eq!(follower.drafts(1), decided);
            assert_eq!(follower.lookahead(1), if decided { 3 } else { 0 });
        }
    }

    fn step_tables() -> Tables {
        // A decode shape's offsets, spread so that no table the fill writes lands in another: the
        // media table sits past the rope, slot, index and block tables.
        Tables {
            t: 4,
            qb: 4,
            win_slots: 4,
            win_pages: 1,
            groups2: 4,
            ix_slots: 16,
            nbytes: 1024 * 1024,
            slots: 64 * 1024,
            cs: [128 * 1024, 192 * 1024],
            cs_inv: [256 * 1024, 320 * 1024],
            ix_vis: [640 * 1024, 656 * 1024],
            cmp_blocks: [672 * 1024, 688 * 1024],
            ix: [vec![704 * 1024], vec![720 * 1024]],
            ix_owner: [vec![vec![]], vec![vec![]]],
            ix_visb: 736 * 1024,
            ix_visb2: 752 * 1024,
            ix_visc: 768 * 1024,
            vmeta: 512 * 1024,
            ..Tables::default()
        }
    }

    fn vision_model(media: Vec<(i64, i64, i64, i64)>) -> Model {
        // a one-row fill of a whole step: every image belongs to the step's one row, which is the
        // row a lone fill is handed, so the row word is 0 (story 19's `media_row`)
        vision_model_rows(
            media
                .into_iter()
                .map(|(start, h, w, base)| (start, h, w, base, 0))
                .collect(),
        )
    }

    fn vision_model_rows(media: Vec<(i64, i64, i64, i64, usize)>) -> Model {
        Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
            marker: 129264,
            media,
        }
    }

    fn one_row<'a>(column: &'a [i64], pos0: &'a [i64], real: &'a [i64]) -> Rows<'a> {
        Rows {
            column,
            pos0,
            real,
            window_first: column,
            window_indptr: &[0, 1],
            window: &[1],
            window_ids: &[1],
            history_indptr: &[0, 1],
            history: &[1],
            before_indptr: &[0, 0],
            before: &[],
        }
    }

    fn pack(model: &Model, tables: &Tables, rows: &Rows<'_>) -> Vec<u8> {
        // `media_table` alone, without a whole step shape: this is the part that decides which
        // images a row's columns merge from
        let mut host = vec![0u8; tables.nbytes];
        let mut w = words(&mut host, tables.nbytes).unwrap();
        media_table(model, tables, &mut w, rows).unwrap();
        host
    }

    fn run_fill(model: &Model, tables: &Tables, rows: &Rows<'_>, positions: &[i64]) -> Vec<u8> {
        // the media table is written by `fill_tokens`, which `fill` reaches with `with_tokens`
        let mut host = vec![0u8; tables.nbytes];
        let last = *positions.iter().max().unwrap_or(&0i64) as usize;
        let cs = vec![0f32; (1 + last) * ROPE];
        fill(
            model,
            tables,
            &mut host,
            rows,
            positions,
            None,
            true,
            None,
            [&cs, &cs],
            None,
        )
        .unwrap();
        host
    }

    fn vmeta_groups(host: &[u8], tables: &Tables) -> Vec<[i64; 4]> {
        // tables.vmeta is a byte offset, and a group is 4 words
        let g = |i: usize| {
            let at = tables.vmeta + 16 * i;
            std::array::from_fn(|j| {
                i32::from_le_bytes(host[at + 4 * j..at + 4 * j + 4].try_into().unwrap()) as i64
            })
        };
        (0..=VMETA_MAX)
            .take_while(|&i| g(i)[1] > 0)
            .map(g)
            .collect()
    }

    #[test]
    fn the_media_table_lists_every_image_of_a_step() {
        // story 04: two images in one step get two groups, in prompt order, and the merge's marker
        let tables = step_tables();
        let model = vision_model(vec![(2, 2, 3, 0), (12, 4, 5, 8)]);
        let (column, pos0, real) = ([0i64], [0i64], [4i64]);
        let host = run_fill(
            &model,
            &tables,
            &one_row(&column, &pos0, &real),
            &[0, 1, 2, 3],
        );
        // the second image's span starts past this step's positions, so only the first is live
        assert_eq!(vmeta_groups(&host, &tables), [[2, 2, 3, 0]]);
    }

    #[test]
    fn a_step_that_carries_two_spans_gets_two_groups() {
        let tables = step_tables();
        // image 0: 2 x 3, positions 2..10; image 1: 4 x 5, positions 10..30 (base 8)
        let model = vision_model(vec![(2, 2, 3, 0), (10, 4, 5, 8)]);
        let (column, pos0, real) = ([0i64], [8i64], [4i64]);
        let host = run_fill(
            &model,
            &tables,
            &one_row(&column, &pos0, &real),
            &[8, 9, 10, 11],
        );
        assert_eq!(
            vmeta_groups(&host, &tables),
            [[-6, 2, 3, 0], [2, 4, 5, 8]],
            "a chunk that starts mid-span takes a negative start, and both images stay distinct"
        );
    }

    #[test]
    fn a_row_whose_column_is_not_zero_still_lists_its_own_images() {
        // A decode fill sees the whole step at once, so `Rows.column` is the row's real step column
        // and not the 0 a prefill chunk uses. The row an image belongs to is then that column, and
        // the test that matches it is the same one: an image of another row's columns is not listed.
        let tables = step_tables();
        let model = vision_model_rows(vec![
            // row 0 at step column 0 with a 2 x 3 image at position 1, row 1 at step column 8 with
            // one at position 9: a decode fill numbers each image by its row's own step column
            (1, 2, 3, 0, 0),
            (9, 2, 3, 6, 8),
        ]);
        let (column, pos0, real) = ([0i64, 8], [0i64, 8], [8i64, 8]);
        let rows = Rows {
            column: &column,
            pos0: &pos0,
            real: &real,
            window_first: &column,
            window_indptr: &[0, 1, 2],
            window: &[1, 1],
            window_ids: &[1, 1],
            history_indptr: &[0, 1, 2],
            history: &[1, 1],
            before_indptr: &[0, 0, 0],
            before: &[],
        };
        assert_eq!(
            vmeta_groups(&pack(&model, &tables, &rows), &tables),
            [[1, 2, 3, 0], [9, 2, 3, 6]],
            "each row's image is listed at that row's own step column"
        );
    }

    #[test]
    fn a_text_step_gets_an_empty_media_table() {
        let tables = step_tables();
        let model = vision_model(vec![]);
        let (column, pos0, real) = ([0i64], [5i64], [1i64]);
        let host = run_fill(&model, &tables, &one_row(&column, &pos0, &real), &[5]);
        assert!(vmeta_groups(&host, &tables).is_empty());
        let w = |at: usize| i32::from_le_bytes(host[at..at + 4].try_into().unwrap()) as i64;
        assert_eq!(
            [
                w(tables.vmeta),
                w(tables.vmeta + 4),
                w(tables.vmeta + 8),
                w(tables.vmeta + 12)
            ],
            [0, -1, 0, 0],
            "the first group is the marker the merge stops at"
        );
    }

    #[test]
    fn a_step_of_too_many_images_fills_the_table_and_drops_the_rest() {
        // A refusal here would be a runner error after the Engine accepted the request, which ends
        // the server (story 14); the fill caps the list instead.
        let tables = step_tables();
        let model = vision_model((0..(VMETA_MAX + 3) as i64).map(|i| (0, 1, 1, i)).collect());
        let (column, pos0, real) = ([0i64], [0i64], [4i64]);
        let host = run_fill(
            &model,
            &tables,
            &one_row(&column, &pos0, &real),
            &[0, 1, 2, 3],
        );
        let live = vmeta_groups(&host, &tables);
        assert_eq!(live.len(), VMETA_MAX);
        assert_eq!(live[VMETA_MAX - 1], [0, 1, 1, VMETA_MAX as i64 - 1]);
    }

    #[test]
    fn the_row_word_reduces_a_step_to_the_row_being_filled() {
        // story 19's bridge from a plan row to a fill: `prefill_row` pushes `column: 0` for the row
        // it fills, and `media_table` lists an image only where the row word is that column
        assert_eq!(media_row(0, 0), 0);
        assert_eq!(media_row(1, 1), 0, "a row lists its own images");
        assert_eq!(
            media_row(0, 1),
            MEDIA_ROW_NONE,
            "a fill of row 1 may not list row 0's image"
        );
        assert_eq!(media_row(1, 0), MEDIA_ROW_NONE);
        assert_eq!(
            MEDIA_ROW_NONE as i64, -1,
            "the column test reads a -1 as no match"
        );
    }

    #[test]
    fn a_row_of_a_multi_row_prefill_lists_its_own_image_only() {
        // Story 19. A step of several prefill rows runs one row at a time
        // (crates/resin-py/src/gaudi_ds41.rs::prefill_row), and two requests of the same prompt
        // length start at the same position, so each row's fill sees columns the other row's image
        // also spans. The row an image belongs to is what keeps them apart: before this, filling row
        // 1 listed row 0's image at row 1's own step column, the merge took it (vit_merge.c), and
        // row 1 read row 0's region rows (reports/step-batch-image-cross-talk.md).
        let tables = step_tables();
        // row 0's image at prompt position 1, row 1's at position 5, both 2 x 3, both rows starting
        // at position 0 — which is what two requests of the same prompt length do
        let model = vision_model_rows(vec![(1, 2, 3, 0, 0), (5, 2, 3, 6, 1)]);
        let (column, pos0, real) = ([0i64], [0i64], [8i64]);
        // filling row 1, which is what the step's second `prefill_row` call asks: `fill_row` reduces
        // the row word to 0 only for that row's images
        let row = |r: usize| {
            vision_model_rows(
                model
                    .media
                    .iter()
                    .map(|&(start, h, w, base, own)| (start, h, w, base, media_row(own, r)))
                    .collect(),
            )
        };
        let host = pack(&row(1), &tables, &one_row(&column, &pos0, &real));
        assert_eq!(
            vmeta_groups(&host, &tables),
            [[5, 2, 3, 6]],
            "story 19: filling row 1 lists row 1's image alone. Row 0's span holds this row's \
             columns too, and a span listed at a column owns it (vit_merge.c), so listing it would \
             merge row 0's region rows over row 1's own columns 1..7"
        );
        // the other side of the same step: filling row 0 lists row 0's image alone
        assert_eq!(
            vmeta_groups(
                &pack(&row(0), &tables, &one_row(&column, &pos0, &real)),
                &tables
            ),
            [[1, 2, 3, 0]]
        );
    }

    #[test]
    fn replay_is_the_rows_own_choice() {
        assert!(replays(true, 256, 2044, false));
        assert!(
            !replays(true, 256, 2044, true),
            "a row that scores prompt logprobs runs whole"
        );
        assert!(
            !replays(true, 256, 0, false),
            "a prompt within the replay span runs whole"
        );
        assert!(!replays(false, 256, 2044, false), "no cut");
        assert!(!replays(true, 0, 2044, false), "no replay span");
    }
}
