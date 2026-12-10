//! Port of `highs/ipm/basiclu/lu_dfs.c`.
//! Copyright (C) 2016-2018 ERGO-Code. MIT licensed.

use super::{u, LuInt};

#[derive(Clone, Copy)]
pub struct SparsePattern<'a> {
    pub begin: &'a [LuInt],
    /// A missing end array denotes lists terminated by a negative index.
    pub end: Option<&'a [LuInt]>,
    pub index: &'a [LuInt],
}

/// Returns the new start of the reached nodes in `xi`, in topological order.
/// The same array provides the position stack below the reached nodes.
pub fn lu_dfs(
    i: LuInt,
    graph: SparsePattern<'_>,
    mut top: LuInt,
    xi: &mut [LuInt],
    pstack: &mut [LuInt],
    marked: &mut [LuInt],
    marker: LuInt,
) -> LuInt {
    if marked[u(i)] == marker {
        return top;
    }
    let mut depth: LuInt = 0;
    marked[u(i)] = marker;
    pstack[0] = i;
    xi[0] = graph.begin[u(i)];
    while depth >= 0 {
        let node = pstack[u(depth)];
        let mut pos = u(xi[u(depth)]);
        let child = if let Some(end) = graph.end {
            let stop = u(end[u(node)]);
            while pos < stop && marked[u(graph.index[pos])] == marker {
                pos += 1;
            }
            if pos < stop {
                graph.index[pos]
            } else {
                -1
            }
        } else {
            while graph.index[pos] >= 0 && marked[u(graph.index[pos])] == marker {
                pos += 1;
            }
            graph.index[pos]
        };
        if child >= 0 {
            xi[u(depth)] = pos as LuInt + 1;
            depth += 1;
            debug_assert!(depth < top);
            marked[u(child)] = marker;
            pstack[u(depth)] = child;
            xi[u(depth)] = graph.begin[u(child)];
        } else {
            depth -= 1;
            top -= 1;
            xi[u(top)] = node;
        }
    }
    top
}
