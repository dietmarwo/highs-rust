//! Safe storage port of `highs/util/HighsHashTree.h` (MIT).
//!
//! Node types and the leaf split and merge thresholds preserve the reference
//! traversal order. The enum replaces C++ pointer tags.

use super::highs_hash::{HighsHashHelpers, HighsHashable};

const BITS_PER_LEVEL: usize = 6;
const BRANCH_FACTOR: usize = 1 << BITS_PER_LEVEL;
const MAX_DEPTH: usize = 9;
const MIN_LEAF_SIZE: usize = 6;
const BURST_THRESHOLD: usize = 54;
const CLASS_INCREMENT: usize = (BURST_THRESHOLD - MIN_LEAF_SIZE) / 3;

pub struct HighsHashTree<K, V = ()> {
    root: Node<K, V>,
}

impl<K, V> Default for HighsHashTree<K, V> {
    fn default() -> Self {
        Self { root: Node::Empty }
    }
}

impl<K: Clone, V: Clone> Clone for HighsHashTree<K, V> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
        }
    }
}

#[derive(Clone, Default)]
enum Node<K, V> {
    #[default]
    Empty,
    List(ListLeaf<K, V>),
    Leaf(InnerLeaf<K, V>),
    Branch(BranchNode<K, V>),
}

#[derive(Clone)]
struct Entry<K, V> {
    key: K,
    value: V,
}

#[derive(Clone)]
struct ListLeaf<K, V> {
    count: usize,
    entries: Vec<Entry<K, V>>,
}

#[derive(Clone, Copy, Default)]
struct Occupation(u64);

impl Occupation {
    fn set(&mut self, pos: u8) {
        self.0 |= 1 << pos;
    }

    fn flip(&mut self, pos: u8) {
        self.0 ^= 1 << pos;
    }

    fn test(self, pos: u8) -> bool {
        self.0 & (1 << pos) != 0
    }

    fn num_set_until(self, pos: u8) -> usize {
        (self.0 >> pos).count_ones() as usize
    }
}

#[derive(Clone)]
struct InnerLeaf<K, V> {
    occupation: Occupation,
    limit: usize,
    entries: Vec<(u16, Entry<K, V>)>,
}

#[derive(Clone)]
struct BranchNode<K, V> {
    occupation: Occupation,
    children: Vec<Node<K, V>>,
}

fn compute_hash<K: HighsHashable>(key: &K) -> u64 {
    HighsHashHelpers::hash(key)
}

fn get_hash_chunk(hash: u64, pos: usize) -> u8 {
    ((hash >> (64 - BITS_PER_LEVEL - pos * BITS_PER_LEVEL)) & (BRANCH_FACTOR as u64 - 1)) as u8
}

fn get_hash_chunks16(hash: u64, pos: usize) -> u16 {
    (hash >> (48 - pos * BITS_PER_LEVEL)) as u16
}

fn get_first_chunk16(hash: u16) -> u8 {
    (hash >> (16 - BITS_PER_LEVEL)) as u8
}

fn entries_to_capacity(n: usize) -> usize {
    MIN_LEAF_SIZE + n.saturating_sub(MIN_LEAF_SIZE).div_ceil(CLASS_INCREMENT) * CLASS_INCREMENT
}

impl<K: HighsHashable + Eq, V> InnerLeaf<K, V> {
    fn new(limit: usize) -> Self {
        Self {
            occupation: Occupation::default(),
            limit,
            entries: Vec::with_capacity(limit),
        }
    }

    fn first_entry(&self, hash: u16, chunk: u8, present: bool) -> usize {
        let start = self.occupation.num_set_until(chunk) - usize::from(present);
        start + self.entries[start..].partition_point(|entry| entry.0 > hash)
    }

    fn find_key(&self, key: &K, hash: u16, mut pos: usize) -> Result<usize, usize> {
        while let Some((candidate, entry)) = self.entries.get(pos) {
            if *candidate != hash {
                break;
            }
            if &entry.key == key {
                return Ok(pos);
            }
            pos += 1;
        }
        Err(pos)
    }

    fn insert_entry(
        &mut self,
        full_hash: u64,
        hash_pos: usize,
        entry: Entry<K, V>,
    ) -> (usize, bool) {
        let hash = get_hash_chunks16(full_hash, hash_pos);
        let chunk = get_first_chunk16(hash);
        let present = self.occupation.test(chunk);
        let pos = self.first_entry(hash, chunk, present);
        let pos = if present {
            match self.find_key(&entry.key, hash, pos) {
                Ok(found) => return (found, false),
                Err(pos) => pos,
            }
        } else {
            self.occupation.set(chunk);
            pos
        };
        debug_assert!(self.entries.len() < self.limit);
        self.entries.insert(pos, (hash, entry));
        (pos, true)
    }

    fn find_entry(&self, full_hash: u64, hash_pos: usize, key: &K) -> Option<usize> {
        let hash = get_hash_chunks16(full_hash, hash_pos);
        let chunk = get_first_chunk16(hash);
        if !self.occupation.test(chunk) {
            return None;
        }
        self.find_key(key, hash, self.first_entry(hash, chunk, true))
            .ok()
    }

    fn erase_entry(&mut self, full_hash: u64, hash_pos: usize, key: &K) -> bool {
        let Some(pos) = self.find_entry(full_hash, hash_pos, key) else {
            return false;
        };
        let chunk = get_first_chunk16(self.entries[pos].0);
        self.entries.remove(pos);
        let shares_chunk = |entry: &(u16, Entry<K, V>)| get_first_chunk16(entry.0) == chunk;
        if !self.entries.get(pos).is_some_and(shares_chunk)
            && (pos == 0 || !shares_chunk(&self.entries[pos - 1]))
        {
            self.occupation.flip(chunk);
        }
        true
    }

    fn rehash(&mut self, hash_pos: usize) {
        self.occupation = Occupation::default();
        for (hash, entry) in &mut self.entries {
            *hash = get_hash_chunks16(compute_hash(&entry.key), hash_pos);
            self.occupation.set(get_first_chunk16(*hash));
        }
        let mut i = 0;
        while i < self.entries.len() {
            let hash = self.entries[i].0;
            let chunk = get_first_chunk16(hash);
            let mut pos = self.occupation.num_set_until(chunk) - 1;
            if pos > i {
                self.entries.swap(i, pos);
                continue;
            }
            while pos < i && self.entries[pos].0 >= hash {
                pos += 1;
            }
            self.entries[pos..=i].rotate_right(1);
            i += 1;
        }
    }
}

impl<K, V> Node<K, V> {
    fn node_type(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::List(_) => 1,
            Self::Leaf(leaf) => 2 + (leaf.limit - MIN_LEAF_SIZE) / CLASS_INCREMENT,
            Self::Branch(_) => 6,
        }
    }

    fn num_entries_estimate(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::List(_) => 1,
            Self::Leaf(leaf) => leaf.limit,
            Self::Branch(_) => BRANCH_FACTOR,
        }
    }

    fn num_entries(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::List(leaf) => leaf.count,
            Self::Leaf(leaf) => leaf.entries.len(),
            Self::Branch(_) => BRANCH_FACTOR,
        }
    }
}

impl<K: HighsHashable + Eq, V> Node<K, V> {
    fn merge_into_leaf(self, leaf: &mut InnerLeaf<K, V>, hash_pos: usize) {
        let mut insert = |entry: Entry<K, V>| {
            leaf.insert_entry(compute_hash(&entry.key), hash_pos, entry);
        };
        match self {
            Self::Empty => {}
            Self::List(list) => list.entries.into_iter().for_each(insert),
            Self::Leaf(inner) => {
                for (_, entry) in inner.entries {
                    insert(entry);
                }
            }
            Self::Branch(_) => unreachable!("a branch does not fit in an inner leaf"),
        }
    }

    fn burst(leaf: InnerLeaf<K, V>, hash: u64, hash_pos: usize) -> BranchNode<K, V> {
        let mut occupation = leaf.occupation;
        let chunk = get_hash_chunk(hash, hash_pos);
        occupation.set(chunk);
        let branch_size = occupation.0.count_ones() as usize;
        let mut children = Vec::with_capacity(branch_size);
        if hash_pos + 1 == MAX_DEPTH {
            children.resize_with(branch_size, || Self::Empty);
            for (hash, entry) in leaf.entries {
                let pos = occupation.num_set_until(get_first_chunk16(hash)) - 1;
                match &mut children[pos] {
                    Self::List(list) => {
                        list.entries.insert(0, entry);
                        list.count += 1;
                    }
                    child => {
                        *child = Self::List(ListLeaf {
                            count: 1,
                            entries: vec![entry],
                        })
                    }
                }
            }
        } else if branch_size == 1 {
            let mut leaf = leaf;
            leaf.rehash(hash_pos + 1);
            children.push(Self::Leaf(leaf));
        } else {
            let mut sizes = [0; BRANCH_FACTOR];
            sizes[occupation.num_set_until(chunk) - 1] = 1;
            for (hash, _) in &leaf.entries {
                sizes[occupation.num_set_until(get_first_chunk16(*hash)) - 1] += 1;
            }
            let mut leaves: Vec<_> = sizes[..branch_size]
                .iter()
                .map(|&len| InnerLeaf::new(entries_to_capacity(len)))
                .collect();
            for (hash, entry) in leaf.entries {
                let pos = occupation.num_set_until(get_first_chunk16(hash)) - 1;
                leaves[pos].insert_entry(compute_hash(&entry.key), hash_pos + 1, entry);
            }
            children.extend(leaves.into_iter().map(Self::Leaf));
        }
        BranchNode {
            occupation,
            children,
        }
    }

    fn insert_recurse(&mut self, hash: u64, hash_pos: usize, entry: Entry<K, V>) -> (&mut V, bool) {
        // Split before borrowing a child into the returned value reference.
        let mut burst_to_list = false;
        if let Self::Leaf(leaf) = self {
            if leaf.entries.len() == BURST_THRESHOLD
                && leaf.find_entry(hash, hash_pos, &entry.key).is_none()
            {
                let Self::Leaf(leaf) = std::mem::take(self) else {
                    unreachable!()
                };
                *self = Self::Branch(Self::burst(leaf, hash, hash_pos));
                burst_to_list = hash_pos + 1 == MAX_DEPTH;
            }
        }
        if matches!(self, Self::Empty) {
            *self = if hash_pos == MAX_DEPTH {
                Self::List(ListLeaf {
                    count: 0,
                    entries: Vec::new(),
                })
            } else {
                Self::Leaf(InnerLeaf::new(MIN_LEAF_SIZE))
            };
        }
        match self {
            Self::List(leaf) => {
                if let Some(pos) = leaf.entries.iter().position(|e| e.key == entry.key) {
                    return (&mut leaf.entries[pos].value, false);
                }
                leaf.entries.push(entry);
                leaf.count += 1;
                (&mut leaf.entries.last_mut().unwrap().value, true)
            }
            Self::Leaf(leaf) => {
                if leaf.entries.len() == leaf.limit {
                    if let Some(pos) = leaf.find_entry(hash, hash_pos, &entry.key) {
                        return (&mut leaf.entries[pos].1.value, false);
                    }
                    leaf.limit += CLASS_INCREMENT;
                    leaf.entries.reserve_exact(leaf.limit - leaf.entries.len());
                }
                let (pos, added) = leaf.insert_entry(hash, hash_pos, entry);
                (&mut leaf.entries[pos].1.value, added)
            }
            Self::Branch(branch) => {
                let chunk = get_hash_chunk(hash, hash_pos);
                let mut pos = branch.occupation.num_set_until(chunk);
                if branch.occupation.test(chunk) {
                    pos -= 1;
                } else {
                    branch.children.insert(pos, Self::Empty);
                    branch.occupation.set(chunk);
                }
                let child = &mut branch.children[pos];
                if burst_to_list {
                    if matches!(child, Self::Empty) {
                        *child = Self::List(ListLeaf {
                            count: 0,
                            entries: Vec::new(),
                        });
                    }
                    let Self::List(leaf) = child else {
                        unreachable!()
                    };
                    leaf.entries.insert(0, entry);
                    leaf.count += 1;
                    (&mut leaf.entries[0].value, true)
                } else {
                    child.insert_recurse(hash, hash_pos + 1, entry)
                }
            }
            Self::Empty => unreachable!(),
        }
    }

    fn erase_recurse(&mut self, hash: u64, hash_pos: usize, key: &K) {
        match self {
            Self::Empty => {}
            Self::List(leaf) => {
                if let Some(pos) = leaf.entries.iter().position(|e| &e.key == key) {
                    leaf.count -= 1;
                    if pos + 1 < leaf.entries.len() {
                        leaf.entries.remove(pos);
                    }
                    // The pinned implementation only overwrites an entry if
                    // it has a successor. It releases the list at count zero.
                    if leaf.count == 0 {
                        *self = Self::Empty;
                    }
                }
            }
            Self::Leaf(leaf) => {
                if leaf.erase_entry(hash, hash_pos, key) {
                    if leaf.entries.is_empty() {
                        *self = Self::Empty;
                    } else {
                        let limit = entries_to_capacity(leaf.entries.len());
                        if limit < leaf.limit {
                            leaf.limit = limit;
                            leaf.entries.shrink_to(limit);
                        }
                    }
                }
            }
            Self::Branch(branch) => {
                let chunk = get_hash_chunk(hash, hash_pos);
                if !branch.occupation.test(chunk) {
                    return;
                }
                let pos = branch.occupation.num_set_until(chunk) - 1;
                branch.children[pos].erase_recurse(hash, hash_pos + 1, key);
                if !matches!(branch.children[pos], Self::Empty) {
                    return;
                }
                branch.occupation.flip(chunk);
                branch.children.remove(pos);
                if branch.children.len() * MIN_LEAF_SIZE <= BURST_THRESHOLD
                    && branch
                        .children
                        .iter()
                        .map(Self::num_entries_estimate)
                        .sum::<usize>()
                        < BURST_THRESHOLD
                {
                    let entries = branch.children.iter().map(Self::num_entries).sum::<usize>();
                    if entries < BURST_THRESHOLD {
                        let mut leaf = InnerLeaf::new(entries_to_capacity(entries));
                        for child in branch.children.drain(..) {
                            child.merge_into_leaf(&mut leaf, hash_pos);
                        }
                        *self = Self::Leaf(leaf);
                    }
                }
            }
        }
    }

    fn find_recurse(&self, hash: u64, hash_pos: usize, key: &K) -> Option<&Entry<K, V>> {
        match self {
            Self::Empty => None,
            Self::List(leaf) => leaf.entries.iter().find(|e| &e.key == key),
            Self::Leaf(leaf) => leaf
                .find_entry(hash, hash_pos, key)
                .map(|pos| &leaf.entries[pos].1),
            Self::Branch(branch) => {
                let chunk = get_hash_chunk(hash, hash_pos);
                branch
                    .occupation
                    .test(chunk)
                    .then(|| branch.occupation.num_set_until(chunk) - 1)
                    .and_then(|pos| branch.children[pos].find_recurse(hash, hash_pos + 1, key))
            }
        }
    }

    fn find_mut_recurse(&mut self, hash: u64, hash_pos: usize, key: &K) -> Option<&mut V> {
        match self {
            Self::Empty => None,
            Self::List(leaf) => leaf
                .entries
                .iter_mut()
                .find(|e| &e.key == key)
                .map(|e| &mut e.value),
            Self::Leaf(leaf) => leaf
                .find_entry(hash, hash_pos, key)
                .map(|pos| &mut leaf.entries[pos].1.value),
            Self::Branch(branch) => {
                let chunk = get_hash_chunk(hash, hash_pos);
                branch
                    .occupation
                    .test(chunk)
                    .then(|| branch.occupation.num_set_until(chunk) - 1)
                    .and_then(|pos| branch.children[pos].find_mut_recurse(hash, hash_pos + 1, key))
            }
        }
    }

    fn find_common_recurse<'a>(
        &'a self,
        other: &'a Self,
        hash_pos: usize,
    ) -> Option<&'a Entry<K, V>> {
        let (first, second) = if self.node_type() <= other.node_type() {
            (self, other)
        } else {
            (other, self)
        };
        match (first, second) {
            (Self::Empty, _) => None,
            (Self::List(leaf), _) => leaf.entries.iter().find(|e| {
                second
                    .find_recurse(compute_hash(&e.key), hash_pos, &e.key)
                    .is_some()
            }),
            (Self::Leaf(leaf), _) => leaf.entries.iter().map(|(_, e)| e).find(|e| {
                second
                    .find_recurse(compute_hash(&e.key), hash_pos, &e.key)
                    .is_some()
            }),
            (Self::Branch(a), Self::Branch(b)) => {
                let mut mask = a.occupation.0 & b.occupation.0;
                while mask != 0 {
                    let chunk = (63 - mask.leading_zeros()) as u8;
                    mask ^= 1 << chunk;
                    let i = a.occupation.num_set_until(chunk) - 1;
                    let j = b.occupation.num_set_until(chunk) - 1;
                    if let Some(entry) =
                        a.children[i].find_common_recurse(&b.children[j], hash_pos + 1)
                    {
                        return Some(entry);
                    }
                }
                None
            }
            _ => unreachable!("nodes are ordered by type"),
        }
    }

    fn for_each_mut_recurse(&mut self, f: &mut impl FnMut(&K, &mut V)) {
        match self {
            Self::Empty => {}
            Self::List(leaf) => {
                for e in &mut leaf.entries {
                    f(&e.key, &mut e.value);
                }
            }
            Self::Leaf(leaf) => {
                for (_, e) in &mut leaf.entries {
                    f(&e.key, &mut e.value);
                }
            }
            Self::Branch(branch) => {
                for child in &mut branch.children {
                    child.for_each_mut_recurse(f);
                }
            }
        }
    }

    fn for_each_recurse(&self, f: &mut impl FnMut(&K, &V) -> bool) -> bool {
        match self {
            Self::Empty => false,
            Self::List(leaf) => leaf.entries.iter().any(|e| f(&e.key, &e.value)),
            Self::Leaf(leaf) => leaf.entries.iter().any(|(_, e)| f(&e.key, &e.value)),
            Self::Branch(branch) => branch.children.iter().any(|node| node.for_each_recurse(f)),
        }
    }
}

impl<K: HighsHashable + Eq, V> HighsHashTree<K, V> {
    pub fn insert(&mut self, key: K, value: V) -> bool {
        self.insert_or_get(key, value).1
    }

    pub fn insert_or_get(&mut self, key: K, value: V) -> (&mut V, bool) {
        self.root
            .insert_recurse(compute_hash(&key), 0, Entry { key, value })
    }

    pub fn erase(&mut self, key: &K) {
        self.root.erase_recurse(compute_hash(key), 0, key);
    }

    pub fn contains(&self, key: &K) -> bool {
        self.find(key).is_some()
    }

    pub fn find(&self, key: &K) -> Option<&V> {
        self.root
            .find_recurse(compute_hash(key), 0, key)
            .map(|e| &e.value)
    }

    pub fn find_mut(&mut self, key: &K) -> Option<&mut V> {
        self.root.find_mut_recurse(compute_hash(key), 0, key)
    }

    pub fn find_common<'a>(&'a self, other: &'a Self) -> Option<(&'a K, &'a V)> {
        self.root
            .find_common_recurse(&other.root, 0)
            .map(|e| (&e.key, &e.value))
    }

    pub fn is_empty(&self) -> bool {
        matches!(self.root, Node::Empty)
    }

    pub fn clear(&mut self) {
        self.root = Node::Empty;
    }

    pub fn for_each_mut(&mut self, mut f: impl FnMut(&K, &mut V)) {
        self.root.for_each_mut_recurse(&mut f);
    }

    pub fn for_each(&self, mut f: impl FnMut(&K, &V) -> bool) -> bool {
        self.root.for_each_recurse(&mut f)
    }
}
