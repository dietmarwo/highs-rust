//! Forrest-Tomlin update with reordering from `lu_update.c` (MIT).

use crate::cxx::cast::f64_to_highs_int;

use super::basiclu_object::{BasicLu, BasicLuError, Basis};
use super::lu_build_factors::FactorInfo;
use super::lu_dfs::{lu_dfs, SparsePattern};
use super::lu_file::{lu_file_compress, lu_file_reappend};
use super::lu_garbage_perm::{lu_garbage_perm, PivotHistory};
use super::lu_list::lu_list_swap;
use super::{u, LuInt};

const GAP: LuInt = -1;

fn find(j: LuInt, index: &[LuInt], mut start: LuInt, end: LuInt) -> LuInt {
    if end >= 0 {
        while start < end && index[u(start)] != j {
            start += 1;
        }
        start
    } else {
        while index[u(start)] != j && index[u(start)] >= 0 {
            start += 1;
        }
        if index[u(start)] == j {
            start
        } else {
            end
        }
    }
}

fn bfs_path(
    m: LuInt,
    j0: LuInt,
    w: SparsePattern<'_>,
    jlist: &mut [LuInt],
    marked: &mut [LuInt],
    queue: &mut [LuInt],
) -> LuInt {
    let end = w.end.expect("row file has explicit ends");
    queue[0] = j0;
    let (mut front, mut tail, mut top) = (0, 1, m);
    'search: while front < tail {
        let j = queue[front];
        front += 1;
        for &k in &w.index[u(w.begin[u(j)])..u(end[u(j)])] {
            if k == j0 {
                let mut j = j;
                while j != j0 {
                    top -= 1;
                    jlist[u(top)] = j;
                    j = -marked[u(j)] - 1;
                }
                top -= 1;
                jlist[u(top)] = j0;
                break 'search;
            }
            if marked[u(k)] >= 0 {
                marked[u(k)] = -j - 1;
                queue[tail] = k;
                tail += 1;
            }
        }
    }
    for &j in &queue[..tail] {
        marked[u(j)] = 0;
    }
    top
}

fn compress_packed(m: usize, begin: &mut [LuInt], index: &mut [LuInt], value: &mut [f64]) -> LuInt {
    let end = u(begin[m]);
    for i in 0..m {
        let pos = u(begin[i]);
        if index[pos] == GAP {
            begin[i] = 0;
        } else {
            begin[i] = index[pos];
            index[pos] = GAP - i as LuInt - 1;
        }
    }
    let mut i = None;
    let mut put = 1;
    let mut nz = 0;
    for get in 1..end {
        let k = index[get];
        if k > GAP {
            debug_assert!(i.is_some());
            index[put] = k;
            value[put] = value[get];
            put += 1;
            nz += 1;
        } else if k < GAP {
            debug_assert!(i.is_none());
            let col = u(GAP - k - 1);
            i = Some(col);
            index[put] = begin[col];
            begin[col] = put as LuInt;
            value[put] = value[get];
            put += 1;
            nz += 1;
        } else if i.take().is_some() {
            index[put] = GAP;
            put += 1;
        }
    }
    debug_assert!(i.is_none());
    begin[m] = put as LuInt;
    nz
}

fn permute(basis: &mut Basis, jlist: &[LuInt], info: &mut FactorInfo) {
    let f = &mut basis.factors;
    let file = &mut basis.file;
    let nswap = jlist.len() - 1;
    let j0 = u(jlist[0]);
    let jn = u(jlist[nswap]);
    let i0 = u(f.pmap[j0]);
    let i_last = u(f.pmap[jn]);

    let begin = file.begin[jn];
    let end = file.end[jn];
    let piv = f.col_pivot[jn];
    for n in (1..=nswap).rev() {
        let j = u(jlist[n]);
        let prev = u(jlist[n - 1]);
        file.begin[j] = file.begin[prev];
        file.end[j] = file.end[prev];
        lu_list_swap(&mut file.flink, &mut file.blink, j as LuInt, prev as LuInt);
        let where_ = u(find(
            j as LuInt,
            &file.data.index,
            file.begin[j],
            file.end[j],
        ));
        if n > 1 {
            file.data.index[where_] = prev as LuInt;
            f.col_pivot[j] = file.data.value[where_];
            file.data.value[where_] = f.col_pivot[prev];
        } else {
            f.col_pivot[j] = file.data.value[where_];
            file.end[j] -= 1;
            file.data.index[where_] = file.data.index[u(file.end[j])];
            file.data.value[where_] = file.data.value[u(file.end[j])];
        }
        record_pivot(info, f.col_pivot[j]);
    }
    file.begin[j0] = begin;
    file.end[j0] = end;
    let where_ = u(find(j0 as LuInt, &file.data.index, begin, end));
    file.data.index[where_] = jn as LuInt;
    f.col_pivot[j0] = file.data.value[where_];
    file.data.value[where_] = piv;
    record_pivot(info, f.col_pivot[j0]);

    let begin = f.u_begin[i0];
    for n in 0..nswap {
        let i = u(f.pmap[u(jlist[n])]);
        let inext = u(f.pmap[u(jlist[n + 1])]);
        f.u_begin[i] = f.u_begin[inext];
        let where_ = u(find(i as LuInt, &f.u.index, f.u_begin[i], -1));
        f.u.index[where_] = inext as LuInt;
        basis.row_pivot[i] = f.u.value[where_];
        f.u.value[where_] = basis.row_pivot[inext];
    }
    f.u_begin[i_last] = begin;
    let where_ = u(find(i_last as LuInt, &f.u.index, begin, -1));
    basis.row_pivot[i_last] = f.u.value[where_];
    let mut end = where_;
    while f.u.index[end] >= 0 {
        end += 1;
    }
    f.u.index[where_] = f.u.index[end - 1];
    f.u.value[where_] = f.u.value[end - 1];
    f.u.index[end - 1] = -1;

    for n in (1..=nswap).rev() {
        let j = jlist[n];
        let i = f.pmap[u(jlist[n - 1])];
        f.pmap[u(j)] = i;
        f.qmap[u(i)] = j;
    }
    f.pmap[j0] = i_last as LuInt;
    f.qmap[i_last] = j0 as LuInt;
}

fn record_pivot(info: &mut FactorInfo, pivot: f64) {
    let x = pivot.abs();
    info.min_pivot = info.min_pivot.min(x);
    info.max_pivot = info.max_pivot.max(x);
}

enum UpdateStatus {
    Ok,
    GrowW(LuInt),
    Singular,
}

impl BasicLu {
    pub fn update(&mut self, tableau_pivot: f64) -> Result<(), BasicLuError> {
        if self.nupdate < 0 || self.ftran_for_update < 0 || self.btran_for_update < 0 {
            return Err(BasicLuError::InvalidCall);
        }
        if self.nforrest == self.dim {
            return Err(BasicLuError::MaximumUpdates);
        }
        loop {
            match lu_update(self, tableau_pivot) {
                UpdateStatus::Ok => return Ok(()),
                UpdateStatus::Singular => return Err(BasicLuError::SingularUpdate),
                UpdateStatus::GrowW(w) => {
                    let file = &mut self.basis.file;
                    file.data.grow(w, self.options.realloc_factor)?;
                    file.end[u(self.dim)] = file.data.index.len() as LuInt;
                }
            }
        }
    }
}

fn lu_update(lu: &mut BasicLu, xtbl: f64) -> UpdateStatus {
    let m = u(lu.dim);
    let nforrest = u(lu.nforrest);
    let pad = lu.options.pad;
    let stretch = lu.options.stretch;
    let diagnosis = lu.diagnostics.as_mut().expect("valid factors");
    let info = &mut diagnosis.info;
    let mut unz = info.u_nz;
    let basis = &mut lu.basis;
    let f = &mut basis.factors;
    let w = &mut basis.file;
    let work = &mut lu.memory;
    let marked = &mut work.marked;
    let jpivot = u(lu.btran_for_update);
    let ipivot = u(f.pmap[jpivot]);
    let oldpiv = f.col_pivot[jpivot];
    let reta = u(basis.r_begin[nforrest])..u(basis.r_begin[nforrest + 1]);
    let nz_roweta = reta.len() as LuInt;

    // Move the diagonal to the end of the pending spike. Failure before
    // inserting the spike leaves a valid basis, and the same spike can retry.
    let mut spike_diag = 0.0;
    let mut have_diag = false;
    let mut put = u(f.u_begin[m]);
    let mut pos = put;
    while f.u.index[pos] >= 0 {
        let i = u(f.u.index[pos]);
        if i != ipivot {
            f.u.index[put] = i as LuInt;
            f.u.value[put] = f.u.value[pos];
            put += 1;
        } else {
            spike_diag = f.u.value[pos];
            have_diag = true;
        }
        pos += 1;
    }
    if have_diag {
        f.u.index[put] = ipivot as LuInt;
        f.u.value[put] = spike_diag;
    }
    let spike = u(f.u_begin[m])..put;
    let nz_spike = spike.len() as LuInt;

    work.marker += 1;
    let marker = work.marker;
    for pos in reta.clone() {
        let i = u(f.l.index[pos]);
        marked[i] = marker;
        work.work1[i] = f.l.value[pos];
    }
    let mut newpiv = spike_diag;
    let mut intersect = 0;
    for pos in spike.clone() {
        let i = u(f.u.index[pos]);
        if marked[i] == marker {
            newpiv -= f.u.value[pos] * work.work1[i];
            intersect += 1;
        }
    }
    if newpiv == 0.0 || newpiv.abs() < lu.options.abstol {
        return UpdateStatus::Singular;
    }
    let piverr = (newpiv - xtbl * oldpiv).abs();

    let mut grow = 0;
    for &i in &f.u.index[spike.clone()] {
        let j = u(f.qmap[u(i)]);
        if w.end[j] == w.begin[u(w.flink[j])] {
            let nz = w.end[j] - w.begin[j];
            grow += nz + 1;
            grow = f64_to_highs_int(grow as f64 + (stretch * (nz + 1) as f64 + pad as f64));
        }
    }
    let room = w.end[m] - w.begin[m];
    if grow > room {
        return UpdateStatus::GrowW(grow - room);
    }

    // Remove the leaving column from both files before attaching the spike.
    let mut pos = u(f.u_begin[ipivot]);
    while f.u.index[pos] >= 0 {
        let i = u(f.u.index[pos]);
        let j = u(f.qmap[i]);
        let end = w.end[j];
        w.end[j] -= 1;
        let where_ = u(find(jpivot as LuInt, &w.data.index, w.begin[j], end));
        w.data.index[where_] = w.data.index[u(end - 1)];
        w.data.value[where_] = w.data.value[u(end - 1)];
        unz -= 1;
        pos += 1;
    }
    f.u.index[u(f.u_begin[ipivot])..pos].fill(GAP);
    f.u_begin[ipivot] = f.u_begin[m];
    f.u_begin[m] += nz_spike;
    f.u.index[u(f.u_begin[m])] = GAP;
    f.u_begin[m] += 1;

    for pos in spike {
        let j = u(f.qmap[u(f.u.index[pos])]);
        if w.end[j] == w.begin[u(w.flink[j])] {
            let nz = w.end[j] - w.begin[j];
            let room = f64_to_highs_int(1.0 + stretch * (nz + 1) as f64 + pad as f64);
            lu_file_reappend(
                j as LuInt,
                m as LuInt,
                &mut w.begin,
                &mut w.end,
                &mut w.flink,
                &mut w.blink,
                &mut w.data.index,
                &mut w.data.value,
                room,
            );
        }
        let end = u(w.end[j]);
        w.end[j] += 1;
        w.data.index[end] = jpivot as LuInt;
        w.data.value[end] = f.u.value[pos];
    }
    unz += nz_spike;
    f.col_pivot[jpivot] = spike_diag;
    basis.row_pivot[ipivot] = spike_diag;

    let (row_reach, col_reach) = work.iwork1.split_at_mut(m);
    let mut first = 0;
    let mut nreach = 0;
    let mut triangular;
    if have_diag {
        triangular = intersect == 0;
        if triangular {
            record_pivot(info, newpiv);
            nreach = u(nz_roweta) + 1;
            row_reach[0] = ipivot as LuInt;
            col_reach[0] = jpivot as LuInt;
            for (n, &i) in f.l.index[reta.clone()].iter().enumerate() {
                row_reach[n + 1] = i;
                col_reach[n + 1] = f.qmap[u(i)];
            }
            lu.updates.nsymperm_total += 1;
        }
    } else {
        // Find an augmenting path and test reach with those edges removed.
        let top = u(bfs_path(
            m as LuInt,
            jpivot as LuInt,
            SparsePattern {
                begin: &w.begin,
                end: Some(&w.end),
                index: &w.data.index,
            },
            row_reach,
            marked,
            col_reach,
        ));
        debug_assert!(top < m - 1);
        let mut rtop = m as LuInt;
        work.marker += 1;
        let marker = work.marker;
        triangular = true;
        for t in top..m - 1 {
            let j = row_reach[t];
            let jnext = row_reach[t + 1];
            let where_ = u(find(jnext, &w.data.index, w.begin[u(j)], w.end[u(j)]));
            w.data.index[where_] = j;
            rtop = lu_dfs(
                j,
                SparsePattern {
                    begin: &w.begin,
                    end: Some(&w.end),
                    index: &w.data.index,
                },
                rtop,
                col_reach,
                &mut work.stack,
                marked,
                marker,
            );
            debug_assert_eq!(col_reach[u(rtop)], j);
            col_reach[u(rtop)] = jnext;
            w.data.index[where_] = jnext;
            if marked[u(jnext)] == marker {
                triangular = false;
                break;
            }
        }
        if triangular {
            let j = row_reach[m - 1];
            rtop = lu_dfs(
                j,
                SparsePattern {
                    begin: &w.begin,
                    end: Some(&w.end),
                    index: &w.data.index,
                },
                rtop,
                col_reach,
                &mut work.stack,
                marked,
                marker,
            );
            debug_assert_eq!(col_reach[u(rtop)], j);
            col_reach[u(rtop)] = jpivot as LuInt;
            marked[u(j)] -= 1;
            let mut pos = u(f.u_begin[ipivot]);
            while f.u.index[pos] >= 0 {
                if marked[u(f.qmap[u(f.u.index[pos])])] == marker {
                    triangular = false;
                }
                pos += 1;
            }
            marked[u(j)] += 1;
        }
        if triangular {
            permute(basis, &row_reach[top..m], info);
            unz -= 1;
            first = u(rtop);
            nreach = m - first;
            for n in first..m {
                row_reach[n] = basis.factors.pmap[u(col_reach[n])];
            }
        }
    }

    let f = &mut basis.factors;
    let w = &mut basis.file;
    if !triangular {
        // Restore triangularity by removing the pivot row from U and
        // committing the nonzero part of the prepared row eta in L.
        for pos in u(w.begin[jpivot])..u(w.end[jpivot]) {
            let j = u(w.data.index[pos]);
            let mut end = u(f.u_begin[u(f.pmap[j])]);
            let mut where_ = None;
            while f.u.index[end] >= 0 {
                if f.u.index[end] == ipivot as LuInt {
                    where_ = Some(end);
                }
                end += 1;
            }
            let where_ = where_.expect("pivot row entry in column file");
            f.u.index[where_] = f.u.index[end - 1];
            f.u.value[where_] = f.u.value[end - 1];
            f.u.index[end - 1] = GAP;
            unz -= 1;
        }
        w.end[jpivot] = w.begin[jpivot];
        f.col_pivot[jpivot] = newpiv;
        basis.row_pivot[ipivot] = newpiv;
        record_pivot(info, newpiv);

        let mut put = reta.start;
        let mut max_eta = 0.0f64;
        for pos in reta.clone() {
            let x = f.l.value[pos];
            if x != 0.0 {
                max_eta = max_eta.max(x.abs());
                f.l.index[put] = f.l.index[pos];
                f.l.value[put] = x;
                put += 1;
            }
        }
        basis.r_begin[nforrest + 1] = put as LuInt;
        info.r_nz += (put - reta.start) as LuInt;
        lu.updates.max_eta = lu.updates.max_eta.max(max_eta);
        first = 0;
        nreach = 1;
        row_reach[0] = ipivot as LuInt;
        col_reach[0] = jpivot as LuInt;
        lu.nforrest += 1;
        lu.updates.nforrest_total += 1;
    }

    if u(lu.pivot_len) + nreach > 2 * m {
        let mut history = PivotHistory {
            col: &mut basis.pivots_col,
            row: &mut basis.pivots_row,
            marked,
            len: lu.pivot_len,
            marker: work.marker,
        };
        lu_garbage_perm(lu.dim, &mut history);
        lu.pivot_len = history.len;
        work.marker = history.marker;
    }
    let end = u(lu.pivot_len) + nreach;
    basis.pivots_row[u(lu.pivot_len)..end].copy_from_slice(&row_reach[first..first + nreach]);
    basis.pivots_col[u(lu.pivot_len)..end].copy_from_slice(&col_reach[first..first + nreach]);
    lu.pivot_len = end as LuInt;

    let used = f.u_begin[m];
    if (used - unz - lu.dim) as f64 > lu.options.compression_threshold * used as f64 {
        let actual = compress_packed(m, &mut f.u_begin, &mut f.u.index, &mut f.u.value);
        debug_assert_eq!(actual, unz);
    }
    let used = w.begin[m];
    let need = f64_to_highs_int(unz as f64 + stretch * unz as f64 + (lu.dim * pad) as f64);
    if (used - need) as f64 > lu.options.compression_threshold * used as f64 {
        let actual = lu_file_compress(
            lu.dim,
            &mut w.begin,
            &mut w.end,
            &w.flink,
            &mut w.data.index,
            &mut w.data.value,
            stretch,
            pad,
        );
        debug_assert_eq!(actual, unz);
    }

    lu.updates.pivot_error = piverr / (1.0 + newpiv.abs());
    info.u_nz = unz;
    info.pivot_len = lu.pivot_len;
    lu.ftran_for_update = -1;
    lu.btran_for_update = -1;
    lu.update_cost_numer += nz_roweta as f64;
    lu.nupdate += 1;
    lu.updates.nupdate_total += 1;
    UpdateStatus::Ok
}
