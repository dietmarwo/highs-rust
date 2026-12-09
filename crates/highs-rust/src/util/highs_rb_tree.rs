//! Port of `highs/util/HighsRbTree.h`: an intrusive red-black tree over
//! nodes stored in arrays (used by the MIP node queue and domain).
//!
//! The C++ class uses CRTP: the implementation supplies `getRbTreeLinks` and
//! `getKey`, and may override `link(z, parent)` (as `CacheMinRbTree` does).
//! Here the implementation is the [`RbTreeImpl`] trait and the tree
//! algorithms are functions over it. Links are `HighsInt` node indices with
//! -1 as "no link", the integral `LinkType` that HiGHS uses.

use crate::util::highs_int::{HighsInt, HighsUInt};

pub const K_NO_LINK: HighsInt = -1;
const K_LEFT: usize = 0;
const K_RIGHT: usize = 1;

/// `RbTreeLinks<HighsInt>`: two children and the parent index + 1 with the
/// color in the top bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RbTreeLinks {
    pub child: [HighsInt; 2],
    pub parent_and_color: HighsUInt,
}

impl RbTreeLinks {
    const COLOR_BIT_POS: u32 = HighsUInt::BITS - 1;
    const COLOR_BIT_MASK: HighsUInt = 1 << Self::COLOR_BIT_POS;

    pub fn get_color(&self) -> bool {
        (self.parent_and_color >> Self::COLOR_BIT_POS) != 0
    }
    pub fn is_black(&self) -> bool {
        !self.get_color()
    }
    pub fn is_red(&self) -> bool {
        self.get_color()
    }
    pub fn make_red(&mut self) {
        self.parent_and_color |= Self::COLOR_BIT_MASK;
    }
    pub fn make_black(&mut self) {
        self.parent_and_color &= !Self::COLOR_BIT_MASK;
    }
    pub fn set_color(&mut self, color: bool) {
        self.make_black();
        self.parent_and_color |= (color as HighsUInt) << Self::COLOR_BIT_POS;
    }
    pub fn set_parent(&mut self, p: HighsInt) {
        self.parent_and_color = (Self::COLOR_BIT_MASK & self.parent_and_color) | (p.wrapping_add(1) as HighsUInt);
    }
    pub fn get_parent(&self) -> HighsInt {
        ((self.parent_and_color & !Self::COLOR_BIT_MASK) as HighsInt) - 1
    }
}

/// The implementation side of the CRTP tree.
pub trait RbTreeImpl {
    type Key: PartialOrd;
    fn links(&self, node: HighsInt) -> &RbTreeLinks;
    fn links_mut(&mut self, node: HighsInt) -> &mut RbTreeLinks;
    fn key(&self, node: HighsInt) -> Self::Key;
    fn root(&self) -> HighsInt;
    fn set_root(&mut self, root: HighsInt);
    /// For `CacheMinRbTree`: the cached first node, if the tree keeps one.
    fn cached_first(&mut self) -> Option<&mut HighsInt> {
        None
    }
}

#[inline]
fn is_red<T: RbTreeImpl>(t: &T, n: HighsInt) -> bool {
    n != K_NO_LINK && t.links(n).is_red()
}
#[inline]
fn is_black<T: RbTreeImpl>(t: &T, n: HighsInt) -> bool {
    n == K_NO_LINK || t.links(n).is_black()
}
#[inline]
fn child<T: RbTreeImpl>(t: &T, n: HighsInt, dir: usize) -> HighsInt {
    t.links(n).child[dir]
}
#[inline]
fn set_child<T: RbTreeImpl>(t: &mut T, n: HighsInt, dir: usize, c: HighsInt) {
    t.links_mut(n).child[dir] = c;
}
#[inline]
fn parent<T: RbTreeImpl>(t: &T, n: HighsInt) -> HighsInt {
    t.links(n).get_parent()
}
#[inline]
fn set_parent<T: RbTreeImpl>(t: &mut T, n: HighsInt, p: HighsInt) {
    t.links_mut(n).set_parent(p);
}

fn rotate<T: RbTreeImpl>(t: &mut T, x: HighsInt, dir: usize) {
    let opp = 1 - dir;
    let y = child(t, x, opp);
    let y_dir = child(t, y, dir);
    set_child(t, x, opp, y_dir);
    if y_dir != K_NO_LINK {
        set_parent(t, y_dir, x);
    }
    let p_x = parent(t, x);
    set_parent(t, y, p_x);
    if p_x == K_NO_LINK {
        t.set_root(y);
    } else {
        let d = ((x != child(t, p_x, dir)) as usize) ^ dir;
        set_child(t, p_x, d, y);
    }
    set_child(t, y, dir, x);
    set_parent(t, x, y);
}

fn insert_fixup<T: RbTreeImpl>(t: &mut T, mut z: HighsInt) {
    let mut p_z = parent(t, z);
    while is_red(t, p_z) {
        let mut z_grand_parent = parent(t, p_z);
        let dir = (child(t, z_grand_parent, K_LEFT) == p_z) as usize;
        let y = child(t, z_grand_parent, dir);
        if is_red(t, y) {
            t.links_mut(p_z).make_black();
            t.links_mut(y).make_black();
            t.links_mut(z_grand_parent).make_red();
            z = z_grand_parent;
        } else {
            if z == child(t, p_z, dir) {
                z = p_z;
                rotate(t, z, 1 - dir);
                p_z = parent(t, z);
                z_grand_parent = parent(t, p_z);
            }
            t.links_mut(p_z).make_black();
            t.links_mut(z_grand_parent).make_red();
            rotate(t, z_grand_parent, dir);
        }
        p_z = parent(t, z);
    }
    let r = t.root();
    t.links_mut(r).make_black();
}

fn transplant<T: RbTreeImpl>(t: &mut T, u: HighsInt, v: HighsInt, nil_parent: &mut HighsInt) {
    let p = parent(t, u);
    if p == K_NO_LINK {
        t.set_root(v);
    } else {
        let d = (u != child(t, p, K_LEFT)) as usize;
        set_child(t, p, d, v);
    }
    if v == K_NO_LINK {
        *nil_parent = p;
    } else {
        set_parent(t, v, p);
    }
}

fn delete_fixup<T: RbTreeImpl>(t: &mut T, mut x: HighsInt, nil_parent: HighsInt) {
    while x != t.root() && is_black(t, x) {
        let p = if x == K_NO_LINK { nil_parent } else { parent(t, x) };
        let dir = (x == child(t, p, K_LEFT)) as usize;
        let mut w = child(t, p, dir);
        if is_red(t, w) {
            t.links_mut(w).make_black();
            t.links_mut(p).make_red();
            rotate(t, p, 1 - dir);
            w = child(t, p, dir);
        }
        if is_black(t, child(t, w, K_LEFT)) && is_black(t, child(t, w, K_RIGHT)) {
            t.links_mut(w).make_red();
            x = p;
        } else {
            if is_black(t, child(t, w, dir)) {
                let c = child(t, w, 1 - dir);
                t.links_mut(c).make_black();
                t.links_mut(w).make_red();
                rotate(t, w, dir);
                w = child(t, p, dir);
            }
            let pc = t.links(p).get_color();
            t.links_mut(w).set_color(pc);
            t.links_mut(p).make_black();
            let c = child(t, w, dir);
            t.links_mut(c).make_black();
            rotate(t, p, 1 - dir);
            x = t.root();
        }
    }
    if x != K_NO_LINK {
        t.links_mut(x).make_black();
    }
}

pub fn empty<T: RbTreeImpl>(t: &T) -> bool {
    t.root() == K_NO_LINK
}

/// `first(x)`: leftmost node of the subtree.
pub fn first_of<T: RbTreeImpl>(t: &T, mut x: HighsInt) -> HighsInt {
    if x == K_NO_LINK {
        return K_NO_LINK;
    }
    loop {
        let l = child(t, x, K_LEFT);
        if l == K_NO_LINK {
            return x;
        }
        x = l;
    }
}

/// `last(x)`: rightmost node of the subtree.
pub fn last_of<T: RbTreeImpl>(t: &T, mut x: HighsInt) -> HighsInt {
    if x == K_NO_LINK {
        return K_NO_LINK;
    }
    loop {
        let r = child(t, x, K_RIGHT);
        if r == K_NO_LINK {
            return x;
        }
        x = r;
    }
}

/// `first()` of `RbTree` (not the cached one).
pub fn first<T: RbTreeImpl>(t: &T) -> HighsInt {
    first_of(t, t.root())
}

pub fn last<T: RbTreeImpl>(t: &T) -> HighsInt {
    last_of(t, t.root())
}

pub fn successor<T: RbTreeImpl>(t: &T, mut x: HighsInt) -> HighsInt {
    let mut y = child(t, x, K_RIGHT);
    if y != K_NO_LINK {
        return first_of(t, y);
    }
    y = parent(t, x);
    while y != K_NO_LINK && x == child(t, y, K_RIGHT) {
        x = y;
        y = parent(t, x);
    }
    y
}

pub fn predecessor<T: RbTreeImpl>(t: &T, mut x: HighsInt) -> HighsInt {
    let mut y = child(t, x, K_LEFT);
    if y != K_NO_LINK {
        return last_of(t, y);
    }
    y = parent(t, x);
    while y != K_NO_LINK && x == child(t, y, K_LEFT) {
        x = y;
        y = parent(t, x);
    }
    y
}

/// `find(key, treeRoot)`: (node, found); if not found, the would-be parent.
pub fn find_from<T: RbTreeImpl>(t: &T, key: &T::Key, tree_root: HighsInt) -> (HighsInt, bool) {
    let mut y = K_NO_LINK;
    let mut x = tree_root;
    while x != K_NO_LINK {
        let kx = t.key(x);
        let cmp: HighsInt = 1 - (kx < *key) as HighsInt + (*key < kx) as HighsInt;
        match cmp {
            0 => {
                y = x;
                x = child(t, y, K_RIGHT);
            }
            1 => return (x, true),
            _ => {
                y = x;
                x = child(t, y, K_LEFT);
            }
        }
    }
    (y, false)
}

pub fn find<T: RbTreeImpl>(t: &T, key: &T::Key) -> (HighsInt, bool) {
    find_from(t, key, t.root())
}

/// `RbTree::link(z, parent)`.
fn link_base<T: RbTreeImpl>(t: &mut T, z: HighsInt, par: HighsInt) {
    set_parent(t, z, par);
    if par == K_NO_LINK {
        t.set_root(z);
    } else {
        let d = (t.key(par) < t.key(z)) as usize;
        set_child(t, par, d, z);
    }
    set_child(t, z, K_LEFT, K_NO_LINK);
    set_child(t, z, K_RIGHT, K_NO_LINK);
    t.links_mut(z).make_red();
    insert_fixup(t, z);
}

/// `link(z, parent)`, including the `CacheMinRbTree` override.
pub fn link_at<T: RbTreeImpl>(t: &mut T, z: HighsInt, par: HighsInt) {
    let kz = t.key(z);
    let kp = if par != K_NO_LINK { Some(t.key(par)) } else { None };
    if let Some(first) = t.cached_first() {
        if *first == par && (par == K_NO_LINK || kz < kp.expect("parent key")) {
            *first = z;
        }
    }
    link_base(t, z, par);
}

/// `link(z)`: descends from the root and links below the last node visited.
pub fn link<T: RbTreeImpl>(t: &mut T, z: HighsInt) {
    let mut y = K_NO_LINK;
    let mut x = t.root();
    while x != K_NO_LINK {
        y = x;
        let d = (t.key(x) < t.key(z)) as usize;
        x = child(t, y, d);
    }
    link_at(t, z, y);
}

/// `RbTree::unlink(z)`.
fn unlink_base<T: RbTreeImpl>(t: &mut T, z: HighsInt) {
    let mut nil_parent = K_NO_LINK;
    let mut y = z;
    let mut y_was_black = is_black(t, y);
    let x;
    if child(t, z, K_LEFT) == K_NO_LINK {
        x = child(t, z, K_RIGHT);
        transplant(t, z, x, &mut nil_parent);
    } else if child(t, z, K_RIGHT) == K_NO_LINK {
        x = child(t, z, K_LEFT);
        transplant(t, z, x, &mut nil_parent);
    } else {
        y = first_of(t, child(t, z, K_RIGHT));
        y_was_black = is_black(t, y);
        x = child(t, y, K_RIGHT);
        if parent(t, y) == z {
            if x == K_NO_LINK {
                nil_parent = y;
            } else {
                set_parent(t, x, y);
            }
        } else {
            let yr = child(t, y, K_RIGHT);
            transplant(t, y, yr, &mut nil_parent);
            let z_right = child(t, z, K_RIGHT);
            set_child(t, y, K_RIGHT, z_right);
            set_parent(t, z_right, y);
        }
        transplant(t, z, y, &mut nil_parent);
        let z_left = child(t, z, K_LEFT);
        set_child(t, y, K_LEFT, z_left);
        set_parent(t, z_left, y);
        let zc = t.links(z).get_color();
        t.links_mut(y).set_color(zc);
    }
    if y_was_black {
        delete_fixup(t, x, nil_parent);
    }
}

/// `unlink(z)`, including the `CacheMinRbTree` override.
pub fn unlink<T: RbTreeImpl>(t: &mut T, z: HighsInt) {
    let cached = t.cached_first().map(|f| *f);
    if let Some(f) = cached {
        if z == f {
            let s = successor(t, f);
            *t.cached_first().expect("cache") = s;
        }
    }
    unlink_base(t, z);
}
