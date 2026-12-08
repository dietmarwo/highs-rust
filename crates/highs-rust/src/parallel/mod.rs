//! Port of `highs/parallel` with serial semantics (R11): `HighsParallel.h`
//! (`initialize_scheduler`, `num_threads`, `thread_num`, `spawn`, `sync`,
//! `TaskGroup`, `for_each`) over the one worker deque of a scheduler with
//! one thread (`HighsTaskExecutor`, `HighsSplitDeque`, `HighsTask`). The
//! work-stealing executor with more than one thread is Phase 15.
//!
//! # Semantics with one thread
//!
//! - `spawn` does not run its task: it is pushed onto the worker's deque.
//!   Only when the deque already holds `kTaskArraySize` (8192) tasks does
//!   `spawn` run the task at once (the deque has "overflown"); its head
//!   still counts it.
//! - `sync` pops the most recently spawned task and runs it, unless it was
//!   cancelled. Above 8192 it only decrements the head (that task ran in
//!   its `spawn`). On an empty deque it does nothing (the original asserts).
//! - `TaskGroup` remembers the deque head at its creation. `task_wait`
//!   syncs until the head is back there; `cancel` marks the group's pending
//!   tasks; the destructor (`finish` here) cancels them and then waits, so
//!   that cancelled tasks are popped without being run. Without stealing,
//!   no root task is ever set, so `checkInterrupt` never throws.
//! - `for_each(start, end, f, grain)` splits the range at `(start + end) >>
//!   1` and spawns the upper halves, runs the lowest chunk and waits: the
//!   chunks run in ascending order.
//!
//! # Differences in form (not in behaviour)
//!
//! - The original's worker deque is thread-local and holds type-erased
//!   tasks. Here a scope (`with_worker_deque`) lends a `WorkerDeque` that
//!   holds the scope's tasks, which may borrow from it; the head (the
//!   original's `ownerData.head`) is thread-local, so nested scopes continue
//!   the outer scope's count. A task receives the deque, so that it can
//!   spawn tasks itself, as the original's tasks do through the
//!   thread-local deque.
//! - The `TaskGroup` destructor is `TaskGroup::finish`, which takes the
//!   deque; a group dropped without it is a programming error of the port.
//! - `for_each` opens a scope of its own for the tasks it spawns (they
//!   borrow its body, which they share through a `RefCell` and run one at
//!   a time).
//!
//! # Domain
//!
//! - More than one thread (Phase 15): `initialize_scheduler` with a count
//!   other than one, or zero (the number of cores), calls
//!   `cxx::ub::not_ported`.
//! - `num_threads` and `thread_num` before `initialize_scheduler`
//!   dereference a null deque in the original: noted (`cxx::ub`).
//! - `cancel` with more than 8192 tasks on the deque writes past the task
//!   array (`HighsSplitDeque::cancelTask`): noted.
//! - `for_each` with `grainSize < 1` on a range longer than the grain size
//!   recurses without end in the original: the port calls
//!   `cxx::ub::endless` instead.
//! - A scope's `sync` with none of its own tasks left would run a task of
//!   an enclosing scope in the original (a `TaskGroup::sync` that the
//!   original asserts against): the port panics.

use crate::cxx::ub;
use crate::util::highs_int::HighsInt;
use std::cell::{Cell, RefCell};

/// `HighsSchedulerConstants::kTaskArraySize`.
pub const K_TASK_ARRAY_SIZE: usize = 8192;

thread_local! {
    /// The number of workers of this thread's scheduler (0: none running).
    static NUM_WORKERS: Cell<i32> = const { Cell::new(0) };
    /// `ownerData.head` of this thread's worker deque.
    static HEAD: Cell<usize> = const { Cell::new(0) };
}

/// `highs::parallel::initialize_scheduler(numThreads)`: a running
/// scheduler ignores the count; `numThreads == 0` is the number of
/// physical cores (`available_core_count`). Serial semantics only: a
/// scheduler of more than one thread (or of a count below one) is Phase 15.
pub fn initialize_scheduler(num_threads: i32) {
    let mut num_threads = num_threads;
    // A running scheduler ignores numThreads, so skip the slow core count
    if num_threads == 0 && !is_running() {
        num_threads = available_core_count() as i32;
    }
    // HighsTaskExecutor::initialize(numThreads)
    if NUM_WORKERS.with(|n| n.get()) != 0 {
        return;
    }
    if num_threads != 1 {
        ub::not_ported("highs::parallel with more than one thread (Phase 15)");
    }
    NUM_WORKERS.with(|n| n.set(1));
    HEAD.with(|h| h.set(0));
}

/// `highs::parallel::available_core_count()` on Linux
/// (HighsTaskExecutor.cpp): the number of distinct (package, core) pairs of
/// the CPUs in the calling thread's affinity mask, read from
/// `/sys/devices/system/cpu/cpuN/topology/`; the fallback is
/// `(std::thread::hardware_concurrency() + 1) / 2`. The affinity mask is
/// read from `/proc/thread-self/status` (`Cpus_allowed_list`, what
/// `sched_getaffinity(0, ...)` returns), the CPU count as
/// `sysconf(_SC_NPROCESSORS_CONF)` (glibc counts the `cpuN` entries of
/// `/sys/devices/system/cpu`) and `hardware_concurrency()` as
/// `get_nprocs()` (glibc reads `/sys/devices/system/cpu/online`).
pub fn available_core_count() -> u32 {
    fn cpu_list(text: &str) -> Option<Vec<usize>> {
        let mut v = Vec::new();
        for part in text.trim().split(',').filter(|p| !p.is_empty()) {
            match part.split_once('-') {
                Some((a, b)) => {
                    let (a, b): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
                    v.extend(a..=b);
                }
                None => v.push(part.trim().parse().ok()?),
            }
        }
        Some(v)
    }
    fn fallback_core_count() -> u32 {
        let online = std::fs::read_to_string("/sys/devices/system/cpu/online").ok().and_then(|t| cpu_list(&t)).map(|v| v.len());
        let n = online.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
        (n as u32 + 1) / 2
    }
    let mut num_cpus = std::fs::read_dir("/sys/devices/system/cpu")
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter(|e| {
                    let n = e.file_name();
                    let n = n.to_string_lossy();
                    n.len() > 3 && n.starts_with("cpu") && n[3..].bytes().all(|c| c.is_ascii_digit())
                })
                .count()
        })
        .unwrap_or(0);
    if num_cpus < 1 {
        num_cpus = 1024; // CPU_SETSIZE
    }
    let status = std::fs::read_to_string("/proc/thread-self/status").unwrap_or_default();
    let Some(affinity) = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).and_then(cpu_list) else {
        return fallback_core_count();
    };
    let mut physical_cores = std::collections::BTreeSet::new();
    for cpu in 0..num_cpus {
        if !affinity.contains(&cpu) {
            continue;
        }
        let prefix = format!("/sys/devices/system/cpu/cpu{cpu}/topology/");
        let (Ok(pkg), Ok(core)) =
            (std::fs::read_to_string(format!("{prefix}physical_package_id")), std::fs::read_to_string(format!("{prefix}core_id")))
        else {
            // Topology files unavailable; fall back
            return fallback_core_count();
        };
        let package_id: i32 = pkg.trim().parse().unwrap_or(0);
        let core_id: i32 = core.trim().parse().unwrap_or(0);
        physical_cores.insert((package_id, core_id));
    }
    if !physical_cores.is_empty() {
        return physical_cores.len() as u32;
    }
    fallback_core_count()
}

/// `HighsTaskExecutor::isRunning()`.
pub fn is_running() -> bool {
    NUM_WORKERS.with(|n| n.get()) != 0
}

/// `HighsTaskExecutor::shutdown()`: the next `initialize_scheduler` starts
/// a new scheduler.
pub fn shutdown_scheduler() {
    NUM_WORKERS.with(|n| n.set(0));
    HEAD.with(|h| h.set(0));
}

/// `highs::parallel::num_threads()`.
pub fn num_threads() -> i32 {
    let n = NUM_WORKERS.with(|n| n.get());
    if n == 0 {
        ub::note("highs::parallel::num_threads without a scheduler (a null deque)");
        return 1;
    }
    n
}

/// `highs::parallel::thread_num()`: the owner of the deque, worker 0.
pub fn thread_num() -> i32 {
    if NUM_WORKERS.with(|n| n.get()) == 0 {
        ub::note("highs::parallel::thread_num without a scheduler (a null deque)");
    }
    0
}

/// `getCurrentHead()` of this thread's worker deque.
pub fn current_head() -> usize {
    HEAD.with(|h| h.get())
}

/// A task: it receives the worker deque, as the original's tasks reach it
/// through the thread-local pointer.
pub type Task<'a> = Box<dyn FnOnce(&mut WorkerDeque<'a>) + 'a>;

struct Slot<'a> {
    task: Option<Task<'a>>,
    cancelled: bool,
}

/// The worker deque of this thread for one scope (see the module comment).
pub struct WorkerDeque<'a> {
    /// The head when the scope began; `slots[k]` is position `base + k`.
    base: usize,
    slots: Vec<Slot<'a>>,
}

/// Runs `f` with this thread's worker deque. The tasks spawned in the
/// scope must be synced in it.
pub fn with_worker_deque<'a, R>(f: impl FnOnce(&mut WorkerDeque<'a>) -> R) -> R {
    let mut deque = WorkerDeque { base: current_head(), slots: Vec::new() };
    let r = f(&mut deque);
    debug_assert_eq!(current_head(), deque.base, "tasks left on the deque at the end of a scope");
    r
}

impl<'a> WorkerDeque<'a> {
    /// `getCurrentHead()`.
    pub fn current_head(&self) -> usize {
        current_head()
    }

    /// `HighsSplitDeque::push(f)`.
    pub fn push(&mut self, f: Task<'a>) {
        let head = current_head();
        if head >= K_TASK_ARRAY_SIZE {
            // task queue is full, execute task directly
            HEAD.with(|h| h.set(head + 1));
            f(self);
            return;
        }
        let k = head - self.base;
        if k < self.slots.len() {
            self.slots[k] = Slot { task: Some(f), cancelled: false };
        } else {
            self.slots.push(Slot { task: Some(f), cancelled: false });
        }
        HEAD.with(|h| h.set(head + 1));
    }

    /// `highs::parallel::sync(localDeque)`: `pop()`, then the task is run
    /// if it was neither cancelled nor run at its spawn.
    pub fn sync(&mut self) {
        let head = current_head();
        if head == 0 {
            // kEmpty: asserted against in the original
            return;
        }
        if head > K_TASK_ARRAY_SIZE {
            // kOverflown: the task was executed during spawn already
            HEAD.with(|h| h.set(head - 1));
            return;
        }
        assert!(head > self.base, "highs::parallel::sync would run a task of an enclosing scope");
        HEAD.with(|h| h.set(head - 1));
        let slot = &mut self.slots[head - 1 - self.base];
        let task = slot.task.take();
        let cancelled = slot.cancelled;
        // HighsTask::run(): run as owner, if not cancelled
        if let Some(task) = task {
            if !cancelled {
                task(self);
            }
        }
    }

    /// `HighsSplitDeque::cancelTask(taskIndex)`.
    pub fn cancel_task(&mut self, task_index: usize) {
        if task_index >= K_TASK_ARRAY_SIZE {
            ub::note("HighsSplitDeque::cancelTask past the task array (an overflown deque)");
            return;
        }
        if task_index >= self.base {
            if let Some(slot) = self.slots.get_mut(task_index - self.base) {
                slot.cancelled = true;
            }
        }
    }
}

/// `highs::parallel::spawn(f)`.
pub fn spawn<'a>(deque: &mut WorkerDeque<'a>, f: impl FnOnce(&mut WorkerDeque<'a>) + 'a) {
    deque.push(Box::new(f));
}

/// `highs::parallel::sync()`.
pub fn sync(deque: &mut WorkerDeque<'_>) {
    deque.sync();
}

/// `highs::parallel::TaskGroup`.
pub struct TaskGroup {
    deque_head: usize,
    finished: bool,
}

impl TaskGroup {
    /// `TaskGroup()`: remembers the deque head.
    pub fn new(deque: &WorkerDeque<'_>) -> Self {
        TaskGroup { deque_head: deque.current_head(), finished: false }
    }

    /// `spawn(f)`.
    pub fn spawn<'a>(&self, deque: &mut WorkerDeque<'a>, f: impl FnOnce(&mut WorkerDeque<'a>) + 'a) {
        spawn(deque, f);
    }

    /// `sync()` (the original asserts that the group has a task left).
    pub fn sync(&self, deque: &mut WorkerDeque<'_>) {
        sync(deque);
    }

    /// `taskWait()`.
    pub fn task_wait(&self, deque: &mut WorkerDeque<'_>) {
        while deque.current_head() > self.deque_head {
            sync(deque);
        }
    }

    /// `cancel()`.
    pub fn cancel(&self, deque: &mut WorkerDeque<'_>) {
        for i in self.deque_head..deque.current_head() {
            deque.cancel_task(i);
        }
    }

    /// `~TaskGroup()`: cancel the group's pending tasks, then wait for them
    /// (cancelled tasks are popped without being run). With one thread no
    /// root task is set, so no interrupt is thrown.
    pub fn finish(mut self, deque: &mut WorkerDeque<'_>) {
        self.cancel(deque);
        self.task_wait(deque);
        self.finished = true;
    }
}

impl Drop for TaskGroup {
    fn drop(&mut self) {
        debug_assert!(self.finished || std::thread::panicking(), "TaskGroup dropped without finish");
    }
}

/// `highs::parallel::for_each(start, end, f, grainSize)`: the chunks of
/// `[start, end)` in the order that one thread runs them (ascending). The
/// tasks it spawns live in a scope of their own on this thread's deque
/// (the head continues the enclosing scope's), and all of them are synced
/// before it returns, as in the original.
pub fn for_each<F: FnMut(HighsInt, HighsInt)>(start: HighsInt, end: HighsInt, f: F, grain_size: HighsInt) {
    let f = RefCell::new(f);
    with_worker_deque(|d| for_each_in(d, start, end, &f, grain_size));
}

/// The body of `for_each` on the scope's deque (its spawned tasks call it
/// for their halves).
fn for_each_in<'a, F: FnMut(HighsInt, HighsInt) + 'a>(
    deque: &mut WorkerDeque<'a>,
    start: HighsInt,
    end: HighsInt,
    f: &'a RefCell<F>,
    grain_size: HighsInt,
) {
    let mut end = end;
    if end - start <= grain_size {
        (f.borrow_mut())(start, end);
    } else if grain_size < 1 {
        // The original spawns for_each(start, end) again for a range it
        // cannot split, and so recurses without end
        ub::endless("highs::parallel::for_each with grainSize < 1 on a range longer than it");
    } else {
        let tg = TaskGroup::new(deque);
        loop {
            let split = (start + end) >> 1;
            let task_end = end;
            tg.spawn(deque, move |d: &mut WorkerDeque<'a>| {
                for_each_in(d, split, task_end, f, grain_size);
            });
            end = split;
            if end - start <= grain_size {
                break;
            }
        }
        (f.borrow_mut())(start, end);
        tg.task_wait(deque);
        // ~TaskGroup
        tg.finish(deque);
    }
}
