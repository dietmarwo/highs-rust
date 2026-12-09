//! Port of `highs/util/HighsSplay.h`: top-down splay trees over nodes stored
//! in arrays, as used by presolve, the clique table and the node queue.
//!
//! The C++ functions take accessor lambdas returning references; here the
//! accessors are a trait. The pointer variables of the original (`lright`,
//! `rleft`), which point either at a local or at a node's child field, are a
//! small enum.

use crate::util::highs_int::HighsInt;

/// Access to the nodes of a splay tree.
pub trait SplayNodes {
    type Key: PartialOrd + Copy;
    fn left(&mut self, node: HighsInt) -> &mut HighsInt;
    fn right(&mut self, node: HighsInt) -> &mut HighsInt;
    fn key(&self, node: HighsInt) -> Self::Key;
}

#[derive(Clone, Copy)]
enum Slot {
    NRight,
    NLeft,
    Left(HighsInt),
    Right(HighsInt),
}

/// `highs_splay(key, root, get_left, get_right, get_key)`: returns the new
/// root, which holds `key` if present.
pub fn highs_splay<T: SplayNodes>(key: T::Key, mut root: HighsInt, t: &mut T) -> HighsInt {
    if root == -1 {
        return -1;
    }
    let mut n_left: HighsInt = -1;
    let mut n_right: HighsInt = -1;
    let mut lright = Slot::NRight;
    let mut rleft = Slot::NLeft;

    fn write<T: SplayNodes>(t: &mut T, s: Slot, v: HighsInt, nl: &mut HighsInt, nr: &mut HighsInt) {
        match s {
            Slot::NRight => *nr = v,
            Slot::NLeft => *nl = v,
            Slot::Left(n) => *t.left(n) = v,
            Slot::Right(n) => *t.right(n) = v,
        }
    }

    loop {
        if key < t.key(root) {
            let left = *t.left(root);
            if left == -1 {
                break;
            }
            if key < t.key(left) {
                let y = left;
                *t.left(root) = *t.right(y);
                *t.right(y) = root;
                root = y;
                if *t.left(root) == -1 {
                    break;
                }
            }
            write(t, rleft, root, &mut n_left, &mut n_right);
            rleft = Slot::Left(root);
            root = *t.left(root);
        } else if key > t.key(root) {
            let right = *t.right(root);
            if right == -1 {
                break;
            }
            if key > t.key(right) {
                let y = right;
                *t.right(root) = *t.left(y);
                *t.left(y) = root;
                root = y;
                if *t.right(root) == -1 {
                    break;
                }
            }
            write(t, lright, root, &mut n_left, &mut n_right);
            lright = Slot::Right(root);
            root = *t.right(root);
        } else {
            break;
        }
    }

    let l = *t.left(root);
    write(t, lright, l, &mut n_left, &mut n_right);
    let r = *t.right(root);
    write(t, rleft, r, &mut n_left, &mut n_right);
    *t.left(root) = n_right;
    *t.right(root) = n_left;
    root
}

/// `highs_splay_link(linknode, root, ...)`.
pub fn highs_splay_link<T: SplayNodes>(linknode: HighsInt, root: &mut HighsInt, t: &mut T) {
    if *root == -1 {
        *t.left(linknode) = -1;
        *t.right(linknode) = -1;
        *root = linknode;
        return;
    }
    *root = highs_splay(t.key(linknode), *root, t);
    if t.key(linknode) < t.key(*root) {
        let l = *t.left(*root);
        *t.left(linknode) = l;
        *t.right(linknode) = *root;
        *t.left(*root) = -1;
    } else {
        debug_assert!(t.key(linknode) > t.key(*root));
        let r = *t.right(*root);
        *t.right(linknode) = r;
        *t.left(linknode) = *root;
        *t.right(*root) = -1;
    }
    *root = linknode;
}

/// `highs_splay_unlink(unlinknode, root, ...)`. With equal keys the node may
/// sit in the right subtree of the splayed root; the original recurses into
/// that subtree's root field, which here is the right child of `root`.
pub fn highs_splay_unlink<T: SplayNodes>(unlinknode: HighsInt, root: &mut HighsInt, t: &mut T) {
    debug_assert!(*root != -1);
    *root = highs_splay(t.key(unlinknode), *root, t);
    if *root != unlinknode {
        let mut sub = *t.right(*root);
        highs_splay_unlink(unlinknode, &mut sub, t);
        *t.right(*root) = sub;
        return;
    }
    if *t.left(unlinknode) == -1 {
        *root = *t.right(unlinknode);
    } else {
        let l = *t.left(unlinknode);
        *root = highs_splay(t.key(unlinknode), l, t);
        let r = *t.right(unlinknode);
        *t.right(*root) = r;
    }
}
