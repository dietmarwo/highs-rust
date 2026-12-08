//! Stage 8a: the functions of `HighsSolve.cpp` on the LP solver object of
//! program 5 (`shim/phase7f.cpp`, operations 14 to 21): `solveLp` with the
//! solver selection, both `solveUnconstrainedLp`,
//! `assessExcessiveObjectiveBoundScaling`, `checkOptimality`, `useHipo` and
//! `solveQp` (up to its solver). A child module of `lp_solver`, whose
//! state, generator and comparison it uses.
//!
//! `solveLp` is traced per iteration as `solveLpSimplex` (op 4) is, and the
//! state is dumped after it as after op 4, together with the two options
//! that the solver selection changes and restores. Calls of solvers that
//! later phases port (IPX, HiPO, PDLP, QP, MIP) are rejected by the
//! generator (`cxx::ub::not_ported`) and counted.

use super::*;
use highs_rust::lp_data::hconst::{HessianFormat, HighsVarType};
use highs_rust::lp_data::highs_options::{K_MIP_IPM_SOLVER_STRING, K_MIP_LP_SOLVER_STRING, K_SOLVER_STRING};
use highs_rust::lp_data::highs_qp_solver_object::HighsQpSolverObject;
use highs_rust::lp_data::highs_solve::{
    assess_excessive_objective_bound_scaling, check_optimality, solve_lp, solve_qp, solve_unconstrained_lp, solve_unconstrained_lp_object, use_hipo,
};
use highs_rust::lp_data::hstruct::HighsUserScaleData;
use highs_rust::model::highs_hessian::HighsHessian;
use highs_rust::model::highs_model::HighsModel;

/// 14: options that stage 8a's functions read.
fn set_option_8a(r: &mut Reader, o: &mut HighsOptions) {
    let text = |r: &mut Reader| String::from_utf8(s_of(r)).unwrap();
    match r.i() {
        0 => o.solver = text(r),
        1 => o.solver_select_strategy = hint(r),
        2 => o.solver_select_require_basis = r.i() != 0,
        3 => o.run_centring = r.i() != 0,
        4 => o.run_crossover = text(r),
        5 => o.hipo_stop_if_no_memory = r.i() != 0,
        6 => o.solve_relaxation = r.i() != 0,
        7 => o.mip_feasibility_tolerance = r.d(),
        8 => o.mip_lp_solver = text(r),
        9 => o.mip_ipm_solver = text(r),
        10 => o.user_objective_scale = hint(r),
        _ => o.user_bound_scale = hint(r),
    }
}

/// A Hessian (triangular) as ops 18 and 21 read it.
fn read_hessian(r: &mut Reader) -> HighsHessian {
    let mut h = HighsHessian::new();
    h.dim_ = hint(r);
    h.format_ = HessianFormat::Triangular;
    h.start_ = r.vi();
    h.index_ = r.vi();
    h.value_ = r.vd();
    h
}

/// Operations 14 to 21 (called by `step_lp_solver`).
pub(super) fn step_8a(st: &mut LState, r: &mut Reader, o: &mut Dump, op: i64) {
    match op {
        14 => set_option_8a(r, &mut st.options.borrow_mut()),
        15 => {
            let message = String::from_utf8(s_of(r)).unwrap();
            let install = r.i() != 0;
            let active = r.i() != 0;
            install_lp_callback(st, install, active);
            st.interrupt_at.set(r.i());
            let status = with_solver_object(st, None, |so| solve_lp(so, &message));
            let traced = std::mem::take(&mut st.trace.borrow_mut().s);
            o.s.extend_from_slice(&traced);
            o.i("status", status as i64);
            let opt = st.options.borrow();
            o.str("opt.solver", opt.solver.as_bytes());
            o.i("opt.hipo_stop_if_no_memory", opt.hipo_stop_if_no_memory as i64);
        }
        16 => {
            let status = with_solver_object(st, None, solve_unconstrained_lp_object);
            o.i("status", status as i64);
        }
        17 => {
            let options = st.options.borrow();
            let status = solve_unconstrained_lp(&options, &st.lp, &mut st.model_status, &mut st.info, &mut st.solution, &mut st.basis);
            o.i("status", status as i64);
        }
        18 => {
            let mut model = HighsModel::default();
            model.lp_ = read_lp(r);
            model.lp_.integrality_ = r.vi::<i64>().into_iter().map(|v| HighsVarType::from_u8(v as u8)).collect();
            model.hessian_ = read_hessian(r);
            let options = st.options.borrow();
            let mut data = HighsUserScaleData {
                user_objective_scale: options.user_objective_scale,
                user_bound_scale: options.user_bound_scale,
                ..HighsUserScaleData::default()
            };
            assess_excessive_objective_bound_scaling(&options, &model, &mut data);
            o.i("suggested_user_objective_scale", data.suggested_user_objective_scale as i64);
            o.i("suggested_user_bound_scale", data.suggested_user_bound_scale as i64);
        }
        19 => {
            let solver_type = String::from_utf8(s_of(r)).unwrap();
            let mut info = st.info.clone();
            if r.i() != 0 {
                info.num_primal_infeasibilities = hint(r);
                info.max_primal_infeasibility = r.d();
                info.sum_primal_infeasibilities = r.d();
                info.num_dual_infeasibilities = hint(r);
                info.max_dual_infeasibility = r.d();
                info.sum_dual_infeasibilities = r.d();
                info.num_semi_infeasibilities = hint(r);
                info.max_semi_infeasibility = r.d();
                info.sum_semi_infeasibilities = r.d();
            }
            let options = st.options.borrow();
            let status = check_optimality(&solver_type, &options, &info, &mut st.model_status);
            o.i("status", status as i64);
        }
        20 => {
            let which = r.i();
            let option = match which {
                0 => K_SOLVER_STRING,
                1 => K_MIP_LP_SOLVER_STRING,
                _ => K_MIP_IPM_SOLVER_STRING,
            };
            let logging = r.i() != 0;
            let v = use_hipo(&st.options.borrow(), option, &st.lp, logging);
            o.i("use_hipo", v as i64);
        }
        21 => {
            let mut model = HighsModel { lp_: st.lp.clone(), hessian_: read_hessian(r) };
            let LState { basis, solution, info, callback, options, timer, profiling, model_status, .. } = st;
            let mut so = HighsQpSolverObject::new(&mut model, basis, solution, info, callback.clone(), options.clone(), timer.clone());
            so.set_profiling(profiling.clone());
            so.model_status_ = *model_status;
            let status = solve_qp(&mut so, "QP");
            *model_status = so.model_status_;
            o.i("status", status as i64);
        }
        _ => unreachable!("op {op}"),
    }
}

// ---------------------------------------------------------------------
// The generator

thread_local! {
    /// solveLp: tried, rejected.
    static SL_SOLVES: RefCell<(u64, u64)> = const { RefCell::new((0, 0)) };
    /// Accepted solveLp by model status.
    static SL_OUTCOMES: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
    /// Accepted solveLp by path: the selection's choice (from its log
    /// line), the unconstrained solver, or simplex without selection.
    static SL_PATHS: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
}

/// The path an accepted `solveLp` took, from the log it wrote.
fn solve_path(log: &[u8]) -> String {
    let text = String::from_utf8_lossy(log);
    let mut path = String::new();
    if let Some(k) = text.find("Solver selection (strategy ") {
        let line = &text[k..];
        let end = line.find('\n').unwrap_or(line.len());
        path.push_str(&line[..end]);
        path.push_str("; ");
    }
    if text.contains("Solving an unconstrained LP") {
        path.push_str("unconstrained");
    } else {
        path.push_str("simplex");
    }
    path
}

const MESSAGES: [&[u8]; 4] = [b"Solving LP", b"", b"Solving the LP with 100%% effort", b"LP"];

/// The generator of the programs with stage 8a's operations, over the
/// stage 7f generator. `log` is the shadow run's log.
struct SGen {
    lg: LGen,
    log: Rc<RefCell<Vec<u8>>>,
}

impl SGen {
    fn new(log: Rc<RefCell<Vec<u8>>>, opt: &HighsOptions) -> Self {
        SGen { lg: LGen::new(opt), log }
    }

    fn option_8a_with(&mut self, key: i64, f: impl FnOnce(&mut Prog)) -> bool {
        self.lg.op(|one| {
            one.i(14).i(key);
            f(one);
        })
    }

    /// The solver and how it is chosen: mostly simplex or the selection
    /// with a strategy that chooses simplex for these LPs (fewer than
    /// `min_num_nz` nonzeros), sometimes a strategy that chooses IPM, an
    /// IPM, PDLP or QP solver, or a value no `solveLp` knows.
    fn solver(&mut self, g: &mut Gen) {
        let solver: &[u8] = match g.below(20) {
            0..=6 => b"simplex",
            7..=15 => b"choose",
            _ => pick(g, &[&b"ipm"[..], b"ipx", b"hipo", b"pdlp", b"hipdlp", b"qpasm", b"qpasm", b"simplx"]),
        };
        self.option_8a_with(0, |one| {
            one.s(solver);
        });
        if solver == b"choose" {
            let strategy = pick(g, &[0, 1, 1, 2, 2, 4, 4, 7, 7, 8, 8, 1, 2, 3, 5, 6]);
            self.option_8a_with(1, |one| {
                one.i(strategy);
            });
        }
    }

    /// One of the other options of op 14.
    fn option_8a(&mut self, g: &mut Gen) {
        let key = pick(g, &[1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11]);
        self.option_8a_with(key, |one| {
            match key {
                1 => one.i(g.below(9) as i64),
                // run_centring sends the solve to IPX: seldom
                3 => one.i(g.coin(20) as i64),
                2 | 5 | 6 => one.i(g.coin(50) as i64),
                4 => one.s(pick(g, &[&b"on"[..], b"off", b"choose"])),
                7 => one.d(pick(g, &[1e-6, 1e-9, 1e-4])),
                8 => one.s(pick(g, &[&b"choose"[..], b"simplex", b"ipm", b"ipx", b"hipo"])),
                9 => one.s(pick(g, &[&b"choose"[..], b"ipx", b"hipo"])),
                _ => one.i(pick(g, &[0, 0, 1, -1, 3, -4, 10, -12])),
            };
        });
    }

    /// `solveLp` (op 15).
    fn solve_lp(&mut self, g: &mut Gen) -> bool {
        self.lg.caps();
        let interrupt_at = if g.coin(8) { 1 + g.below(30) as i64 } else { 0 };
        let (install, active) = (g.coin(90), g.coin(92));
        let message = pick(g, &MESSAGES);
        self.solve_lp_with(message, install, active, interrupt_at)
    }

    fn solve_lp_with(&mut self, message: &[u8], install: bool, active: bool, interrupt_at: i64) -> bool {
        let before = self.log.borrow().len();
        let accepted = self.lg.op(|one| {
            one.i(15).s(message).i(install as i64).i(active as i64).i(interrupt_at);
        });
        SL_SOLVES.with(|c| {
            let mut c = c.borrow_mut();
            c.0 += 1;
            c.1 += (!accepted) as u64;
        });
        if accepted {
            let outcome = util_model_status(self.lg.st.model_status);
            SL_OUTCOMES.with(|c| *c.borrow_mut().entry(outcome).or_insert(0) += 1);
            let path = solve_path(&self.log.borrow()[before..]);
            SL_PATHS.with(|c| *c.borrow_mut().entry(path).or_insert(0) += 1);
        }
        accepted
    }

    /// `solveUnconstrainedLp`, either overload (ops 16, 17).
    fn unconstrained(&mut self, g: &mut Gen) {
        let op = pick(g, &[16, 17]);
        self.lg.op(|one| {
            one.i(op);
        });
    }

    /// `checkOptimality` (op 19).
    fn check_optimality(&mut self, g: &mut Gen) {
        let solver_type = pick(g, &[&b"LP"[..], b"QP", b"MIP"]);
        let set = g.coin(70);
        let nums = (pick(g, &[0, 0, 0, 1, 3]), pick(g, &[0, 0, -1, 2]), pick(g, &[0, 0, 0, 1, 4]));
        let d = |g: &mut Gen| pick(g, &[0.0, 1e-7, 0.5, 3.0, 1e10]);
        let vals = [d(g), d(g), d(g), d(g), d(g), d(g)];
        self.lg.op(|one| {
            one.i(19).s(solver_type).i(set as i64);
            if set {
                one.i(nums.0).d(vals[0]).d(vals[1]).i(nums.1).d(vals[2]).d(vals[3]).i(nums.2).d(vals[4]).d(vals[5]);
            }
        });
    }

    /// `useHipo` (op 20).
    fn use_hipo(&mut self, g: &mut Gen) {
        let which = g.below(3) as i64;
        let logging = g.coin(50);
        self.lg.op(|one| {
            one.i(20).i(which).i(logging as i64);
        });
    }

    /// `solveQp` (op 21) with a Hessian of a wrong dimension (the error
    /// return), or of the right one (rejected: the QP solvers).
    fn solve_qp(&mut self, g: &mut Gen) {
        let nc = self.lg.st.lp.num_col_ as i64;
        let dim = pick(g, &[nc + 1, nc + 2, 0, 0, nc]);
        let h = diagonal_hessian(dim, &vec![1.0; dim.max(0) as usize]);
        self.lg.op(|one| encode_hessian(one, &h));
    }

    /// `assessExcessiveObjectiveBoundScaling` (op 18) on `lp` scaled to
    /// extremes, with integrality and a Hessian sometimes.
    fn assess(&mut self, g: &mut Gen, lp: &HighsLp) {
        let model = extreme_model(g, lp);
        self.lg.op(|one| encode_assess(one, &model));
    }

    /// One of the operations between solves: those of stage 7f, and
    /// stage 8a's.
    fn step(&mut self, g: &mut Gen) {
        match g.below(30) {
            0..=19 => self.lg.step(g),
            20 | 21 => self.option_8a(g),
            22 => self.solver(g),
            23 => self.unconstrained(g),
            24 | 25 => {
                let lp = random_lp(g);
                self.assess(g, &lp);
            }
            26 => self.check_optimality(g),
            27 => self.use_hipo(g),
            28 => self.solve_qp(g),
            _ => {
                let level = pick(g, &[0, 0, 1, 2]);
                self.lg.op(|one| {
                    one.i(1).i(24).i(level);
                });
            }
        }
    }
}

/// A triangular Hessian with `diag` on its diagonal (dimension `dim`).
fn diagonal_hessian(dim: i64, diag: &[f64]) -> (i64, Vec<i64>, Vec<i64>, Vec<f64>) {
    let n = dim.max(0) as usize;
    let start: Vec<i64> = (0..=n as i64).collect();
    let index: Vec<i64> = (0..n as i64).collect();
    (dim, start, index, diag[..n].to_vec())
}

fn encode_hessian(one: &mut Prog, h: &(i64, Vec<i64>, Vec<i64>, Vec<f64>)) {
    one.i(21);
    encode_hessian_body(one, h);
}

fn encode_hessian_body(one: &mut Prog, h: &(i64, Vec<i64>, Vec<i64>, Vec<f64>)) {
    one.i(h.0).vi(&h.1).vi(&h.2).vd(&h.3);
}

/// A model for op 18: the LP, integrality (empty or one per column) and a
/// Hessian.
struct AssessModel {
    lp: HighsLp,
    integrality: Vec<i64>,
    hessian: (i64, Vec<i64>, Vec<i64>, Vec<f64>),
}

fn encode_assess(one: &mut Prog, m: &AssessModel) {
    let lp = &m.lp;
    let a = &lp.a_matrix_;
    one.i(18)
        .i(lp.num_col_ as i64)
        .i(lp.num_row_ as i64)
        .vd(&lp.col_cost_)
        .vd(&lp.col_lower_)
        .vd(&lp.col_upper_)
        .vd(&lp.row_lower_)
        .vd(&lp.row_upper_)
        .vi(&a.start_)
        .vi(&a.index_)
        .vd(&a.value_)
        .i(lp.sense_ as i64)
        .d(lp.offset_)
        .s(&lp.model_name_)
        .i(0)
        .vi(&m.integrality);
    encode_hessian_body(one, &m.hessian);
}

/// `lp` with costs, bounds and matrix values scaled by powers of ten
/// (extremes included), some costs zero, and integrality and a Hessian
/// sometimes.
fn extreme_model(g: &mut Gen, lp: &HighsLp) -> AssessModel {
    let mut lp = lp.clone();
    let scales = [1.0, 1.0, 1e-6, 1e-9, 1e7, 1e10, 1e-3, 1e4];
    let cs = pick(g, &scales);
    let bs = pick(g, &scales);
    let rs = pick(g, &scales);
    let ms = pick(g, &[1.0, 1.0, 1e-5, 1e6]);
    let zero_costs = g.coin(10);
    for c in lp.col_cost_.iter_mut() {
        *c = if zero_costs { 0.0 } else { *c * cs };
    }
    for v in lp.col_lower_.iter_mut().chain(lp.col_upper_.iter_mut()) {
        *v *= bs;
    }
    for v in lp.row_lower_.iter_mut().chain(lp.row_upper_.iter_mut()) {
        *v *= rs;
    }
    for v in lp.a_matrix_.value_.iter_mut() {
        *v *= ms;
    }
    let nc = lp.num_col_ as usize;
    let integrality: Vec<i64> = if g.coin(35) { (0..nc).map(|_| pick(g, &[0, 0, 1, 1, 2, 3, 4])).collect() } else { Vec::new() };
    let hessian = if g.coin(25) && nc > 0 {
        let hs = pick(g, &[1.0, 1e-7, 1e8]);
        let diag: Vec<f64> = (0..nc).map(|_| pick(g, &[0.0, 1.0, 2.5, 0.01]) * hs).collect();
        diagonal_hessian(nc as i64, &diag)
    } else {
        (0, vec![0], Vec::new(), Vec::new())
    };
    AssessModel { lp, integrality, hessian }
}

/// A program: options (of stages 7f and 8a), the solver, an LP, perhaps a
/// basis, `solveLp`; then rounds of other operations, each followed by
/// `solveLp`.
fn gen_solve_lp_program(g: &mut Gen, log: Rc<RefCell<Vec<u8>>>, opt: &HighsOptions, base_lp: Option<&HighsLp>, rounds: u64, steps: u64) -> SGen {
    let mut sg = SGen::new(log, opt);
    for _ in 0..g.below(3) {
        sg.lg.option(g);
    }
    for _ in 0..g.below(3) {
        sg.lg.option_f(g);
    }
    for _ in 0..g.below(3) {
        sg.option_8a(g);
    }
    sg.solver(g);
    let lp = match base_lp {
        Some(lp) => lp.clone(),
        None => random_lp(g),
    };
    if !sg.lg.load(g, &lp) {
        return sg;
    }
    match g.below(8) {
        0 | 1 => sg.lg.raw_basis(g),
        2 => sg.lg.alien_basis(g),
        _ => {}
    }
    sg.solve_lp(g);
    for _ in 0..rounds {
        for _ in 0..g.below(steps + 1) {
            sg.step(g);
        }
        sg.solve_lp(g);
    }
    if g.coin(30) {
        sg.lg.op(|one| {
            one.i(7);
        });
    }
    sg
}

fn report_solve_lp() {
    SL_SOLVES.with(|c| {
        let c = c.borrow();
        eprintln!("    solveLp: {} tried, {} rejected", c.0, c.1);
    });
    SL_OUTCOMES.with(|c| eprintln!("    accepted solveLp by model status: {:?}", *c.borrow()));
    SL_PATHS.with(|c| {
        for (path, n) in c.borrow().iter() {
            eprintln!("      accepted solveLp {n}: {path}");
        }
    });
}

/// An LP without rows, or with rows and no nonzeros: unconstrained.
fn unconstrained_lp(g: &mut Gen) -> HighsLp {
    let inf = f64::INFINITY;
    let nc = g.below(8) as usize;
    let nr = if g.coin(50) { 0 } else { 1 + g.below(4) as usize };
    let bound = |g: &mut Gen| -> (f64, f64) {
        match g.below(12) {
            0 => (-inf, inf),
            1 => (0.0, inf),
            2 => (-inf, 0.0),
            3 => (2.0, 1.0),
            4 => (inf, -inf),
            5 => (inf, 3.0),
            6 => (1.0, -inf),
            7 => (-1.0, 1.0),
            8 => (5.0, 5.0),
            9 => (1e-8, 2.0),
            10 => (-3.0, -1e-9),
            _ => (0.0, 1.0),
        }
    };
    let mut cl = Vec::new();
    let mut cu = Vec::new();
    for _ in 0..nc {
        let (l, u) = bound(g);
        cl.push(l);
        cu.push(u);
    }
    let cost: Vec<f64> = (0..nc).map(|_| pick(g, &[0.0, 0.0, 1.0, -1.0, 1e-8, -1e-8, 2.5, 1e-6, -3e5])).collect();
    let mut rl = Vec::new();
    let mut ru = Vec::new();
    for _ in 0..nr {
        let (l, u) = bound(g);
        rl.push(l);
        ru.push(u);
    }
    let start = vec![0; nc + 1];
    let mut lp = lp_colwise(&cost, &cl, &cu, &rl, &ru, &start, &[], &[], g.coin(30), b"unconstrained");
    lp.offset_ = pick(g, &[0.0, 0.0, 1.5, -7.0]);
    lp
}

/// `solveLp` and the other functions of `HighsSolve.cpp` on random LPs.
#[test]
fn solve_lp_programs_match() {
    let mut g = Gen::new(0x736c_7072);
    let mut t = Tally::default();
    for case in 0..n(600) {
        let rounds = g.below(4);
        let dev: i32 = pick(&mut g, &[0, 0, 1, 2, 3]);
        let log = Rc::new(RefCell::new(Vec::new()));
        let gen_opt = rust_options(&log, dev as HighsInt);
        let base = if g.coin(12) { Some(unconstrained_lp(&mut g)) } else { None };
        let sg = gen_solve_lp_program(&mut g, log, &gen_opt, base.as_ref(), rounds, 5);
        sg.lg.finish(&mut t, case, dev, "solve lp", &gen_opt);
    }
    report(&t, "solveLp programs");
    report_solve_lp();
    report_lp_solver();
}

/// The models of `check/instances`: `assessExcessiveObjectiveBoundScaling`
/// on every model the readers read (with its integrality and Hessian),
/// and `solveLp` with simplex or with each selection strategy on the LPs
/// (no integrality, no Hessian, with rows, at most 3,000 variables and
/// rows).
#[test]
fn solve_lp_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let mut g = Gen::new(0x736c_696e);
    let mut t = Tally::default();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let mut models = Vec::new();
    let mut excluded = Vec::new();
    for f in files.iter() {
        let path = f.to_str().unwrap().as_bytes().to_vec();
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let mut model = HighsModel::default();
        let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else {
            excluded.push(format!("{name}: no reader"));
            continue;
        };
        let _ = reader.read_model_from_file(&quiet, &path, &mut model);
        let mut lp = model.lp_;
        lp.set_matrix_dimensions();
        lp.a_matrix_.ensure_colwise();
        if lp.a_matrix_.start_.len() != lp.num_col_ as usize + 1 {
            excluded.push(format!("{name}: not read"));
            continue;
        }
        lp.col_names_.clear();
        lp.row_names_.clear();
        let h = &model.hessian_;
        let hessian = if h.dim_ > 0 {
            (h.dim_ as i64, h.start_.iter().map(|&v| v as i64).collect(), h.index_.iter().map(|&v| v as i64).collect(), h.value_.clone())
        } else {
            (0, vec![0], Vec::new(), Vec::new())
        };
        models.push((name, lp, hessian));
    }
    eprintln!("    instances: {} models; excluded: {}", models.len(), excluded.join("; "));
    let mut case = 0;
    let mut solved = 0;
    for round in 0..3 * scale() {
        for (k, (name, lp, hessian)) in models.iter().enumerate() {
            let combo = round as usize * models.len() + k;
            let dev: i32 = pick(&mut g, &[0, 0, 1, 2]);
            let log = Rc::new(RefCell::new(Vec::new()));
            let gen_opt = rust_options(&log, dev as HighsInt);
            let mut sg = SGen::new(log, &gen_opt);
            // The assessment, with user scaling and tolerances in turn.
            if combo % 3 == 1 {
                sg.option_8a_with(10, |one| {
                    one.i([1, -2, 4][combo / 3 % 3]);
                });
            }
            if combo % 4 == 2 {
                sg.option_8a_with(11, |one| {
                    one.i([-1, 3][combo / 4 % 2]);
                });
            }
            if combo % 5 == 3 {
                sg.option_8a_with(6, |one| {
                    one.i(1);
                });
            }
            let integrality: Vec<i64> = lp.integrality_.iter().map(|&v| v as i64).collect();
            let model = AssessModel { lp: lp.clone(), integrality, hessian: hessian.clone() };
            sg.lg.op(|one| encode_assess(one, &model));
            let is_lp = lp.integrality_.iter().all(|&v| v == HighsVarType::Continuous) && hessian.0 == 0;
            if is_lp && lp.num_row_ > 0 && lp.num_col_ + lp.num_row_ <= 3000 {
                let mut plain = lp.clone();
                plain.integrality_.clear();
                // simplex, or the selection with strategies 1 to 8 in turn
                let strategy = (solved % 9) as i64;
                solved += 1;
                sg.option_8a_with(0, |one| {
                    one.s(if strategy == 0 { b"simplex" } else { b"choose" });
                });
                sg.option_8a_with(1, |one| {
                    one.i(strategy);
                });
                sg.lg.op(|one| {
                    one.i(13).i(0).i((combo % 5) as i64);
                });
                if sg.lg.load(&mut g, &plain) {
                    sg.solve_lp(&mut g);
                    if g.coin(40) {
                        sg.lg.change_costs(&mut g);
                        sg.solve_lp(&mut g);
                    }
                }
            }
            let _ = name;
            sg.lg.finish(&mut t, case, dev, "solve lp instance", &gen_opt);
            case += 1;
        }
    }
    report(&t, "solveLp on instances");
    report_solve_lp();
    report_lp_solver();
}

// ---------------------------------------------------------------------
// Deterministic edges

impl LEdge {
    fn option_8a(&mut self, key: i64, f: impl FnOnce(&mut Prog)) {
        self.op(|one| {
            one.i(14).i(key);
            f(one);
        });
    }
    fn solver(&mut self, solver: &[u8]) {
        self.option_8a(0, |one| {
            one.s(solver);
        });
    }
    fn strategy(&mut self, strategy: i64) {
        self.option_8a(1, |one| {
            one.i(strategy);
        });
    }
    fn solve_lp(&mut self, message: &[u8]) {
        self.lg.caps();
        self.op(|one| {
            one.i(15).s(message).i(1).i(1).i(0);
        });
    }
    /// `solveLp` that may call a solver of a later phase: (accepted,
    /// the notes of a rejection).
    fn try_solve_lp(&mut self, message: &[u8]) -> (bool, Vec<&'static str>) {
        self.lg.caps();
        let ok = self.lg.op(|one| {
            one.i(15).s(message).i(1).i(1).i(0);
        });
        (ok, if ok { Vec::new() } else { self.lg.last_notes.clone() })
    }
}

#[test]
fn solve_lp_edges_match() {
    let inf = f64::INFINITY;
    let mut t = Tally::default();
    let mut case = 0;
    let mut next = || {
        case += 1;
        case
    };
    let feasible = small_lp(
        &[vec![1.0, 2.0, 0.0], vec![3.0, 1.0, 1.0], vec![0.0, 1.0, 4.0]],
        &[-1.0, -2.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[4.0, inf, 3.0],
        &[-inf, 1.0, -inf],
        &[8.0, 9.0, 6.0],
    );
    let mut rejected: BTreeMap<String, u64> = BTreeMap::new();

    // 1. Unconstrained LPs: no rows, or rows and no nonzeros; every kind of
    //    column (inconsistent bounds with infinite ends, free, positive and
    //    negative duals with infinite bounds, small duals), zero costs,
    //    minimizing and maximizing, with and without names; through
    //    solveLp and both overloads of solveUnconstrainedLp.
    {
        let cols: [(f64, f64, f64); 16] = [
            (2.0, 1.0, 1.0),
            (inf, -inf, 1.0),
            (inf, 3.0, -2.0),
            (inf, 3.0, 2.0),
            (1.0, -inf, 1.0),
            (1.0, -inf, -1.0),
            (-inf, inf, 0.0),
            (-inf, inf, 1.5),
            (0.0, inf, 1.0),
            (-inf, 4.0, 1.0),
            (0.0, inf, -1.0),
            (-inf, 4.0, -1.0),
            (0.0, 5.0, 1e-8),
            (-inf, 5.0, -1e-8),
            (2.0, 2.0, 0.0),
            (-1.0, 1.0, 0.0),
        ];
        let rows: [(f64, f64); 5] = [(-inf, inf), (1.0, 2.0), (-2.0, -1.0), (-1e-8, 1e-8), (0.0, 0.0)];
        for (k, op) in [15, 16, 17, 15, 16, 17].into_iter().enumerate() {
            for maximize in [false, true] {
                for with_rows in [false, true] {
                    let mut e = LEdge::new([0, 1, 2][k % 3]);
                    let nr = if with_rows { 1 + k % 5 } else { 0 };
                    let (cl, (cu, cost)): (Vec<f64>, (Vec<f64>, Vec<f64>)) = cols.iter().map(|&(l, u, c)| (l, (u, c))).unzip();
                    let rl: Vec<f64> = rows[..nr].iter().map(|r| r.0).collect();
                    let ru: Vec<f64> = rows[..nr].iter().map(|r| r.1).collect();
                    let start = vec![0; cols.len() + 1];
                    let mut lp = lp_colwise(&cost, &cl, &cu, &rl, &ru, &start, &[], &[], maximize, b"unconstrained");
                    lp.offset_ = 2.5;
                    e.load(&lp, k >= 3);
                    if op == 15 {
                        e.solve_lp(b"Solving the unconstrained LP");
                    } else {
                        e.op(|one| {
                            one.i(op);
                        });
                    }
                    e.check(&mut t, next());
                }
            }
        }
        // One feasible and one with only zero costs; and an empty LP.
        for (cost, cl, cu) in [
            (vec![1.0, -1.0, 0.0], vec![0.0, -inf, -1.0], vec![inf, 0.0, 1.0]),
            (vec![0.0, 0.0], vec![-inf, 1.0], vec![inf, 2.0]),
            (vec![], vec![], vec![]),
        ] {
            for op in [15, 16, 17] {
                let mut e = LEdge::new(1);
                let start = vec![0; cost.len() + 1];
                let lp = lp_colwise(&cost, &cl, &cu, &[], &[], &start, &[], &[], false, b"small");
                e.load(&lp, true);
                if op == 15 {
                    e.solve_lp(b"LP");
                } else {
                    e.op(|one| {
                        one.i(op);
                    });
                }
                e.check(&mut t, next());
            }
        }
        // solveUnconstrainedLp on an LP with nonzeros: the error return.
        for op in [16, 17] {
            let mut e = LEdge::new(1);
            e.load(&feasible, false);
            e.op(|one| {
                one.i(op);
            });
            e.check(&mut t, next());
        }
    }

    // 2. The selection: each strategy, on an LP it sends to simplex (few
    //    nonzeros), with a useful basis (no log line), with a required
    //    basis and crossover off, without rows; then solver values that
    //    solveLp passes to simplex (qpasm, an unknown value), and the
    //    debug level's assessLp.
    {
        for strategy in 0..=8 {
            for setup in 0..5 {
                let mut e = LEdge::new([0, 1, 2][setup % 3]);
                e.solver(b"choose");
                e.strategy(strategy);
                match setup {
                    1 => {
                        e.option_8a(2, |one| {
                            one.i(1);
                        });
                        e.option_8a(4, |one| {
                            one.s(b"off");
                        });
                    }
                    3 => e.option_8a(5, |one| {
                        one.i(1);
                    }),
                    _ => {}
                }
                if setup == 4 {
                    let lp = lp_colwise(&[1.0, -1.0], &[0.0, -2.0], &[1.0, 2.0], &[], &[], &[0, 0, 0], &[], &[], false, b"no rows");
                    e.load(&lp, false);
                } else {
                    e.load(&feasible, false);
                }
                if setup == 2 {
                    e.op(|one| {
                        one.i(2).i(1).i(0).i(1).vi(&[1i64, 0, 1]).vi(&[1i64, 0, 0]);
                    });
                }
                let (ok, notes) = e.try_solve_lp(b"Solving LP");
                if !ok {
                    *rejected.entry(format!("strategy {strategy} setup {setup}: {}", notes.first().copied().unwrap_or(""))).or_insert(0) += 1;
                    continue;
                }
                // A second solve from the optimal basis (useful now).
                e.solve_lp(b"Solving LP again");
                e.check(&mut t, next());
            }
        }
        for solver in [&b"qpasm"[..], b"simplx", b"simplex"] {
            for level in [0, 1, 2] {
                let mut e = LEdge::new(1);
                e.solver(solver);
                e.option(24, level);
                e.load(&feasible, true);
                e.solve_lp(b"Solving LP");
                e.solve_lp(b"");
                e.check(&mut t, next());
            }
        }
        // The IPM, PDLP and centring requests: rejected, counted.
        for (solver, centring) in [(&b"ipm"[..], false), (b"ipx", false), (b"hipo", false), (b"pdlp", false), (b"hipdlp", false), (b"simplex", true)] {
            let mut e = LEdge::new(1);
            e.solver(solver);
            if centring {
                e.option_8a(3, |one| {
                    one.i(1);
                });
            }
            e.load(&feasible, false);
            let (ok, notes) = e.try_solve_lp(b"Solving LP");
            assert!(!ok, "{} solved", String::from_utf8_lossy(solver));
            *rejected.entry(format!("solver {}: {}", String::from_utf8_lossy(solver), notes.first().copied().unwrap_or(""))).or_insert(0) += 1;
        }
    }

    // 3. A large LP (more than min_num_nz = 30808 nonzeros) on which the
    //    fitted models of strategies 1 and 2, and strategies 7 and 8, are
    //    evaluated; searched on the port for one where they choose simplex
    //    (an iteration limit of 0 keeps the solve short).
    {
        use highs_rust::util::highs_solver_select::{select_solver, HighsSolverSelect};
        let mut g = Gen::new(0x736c_6c67);
        let mut found = 0;
        let mut tried = 0;
        while found < 4 && tried < 60 {
            tried += 1;
            let nr = 150 + g.below(250) as usize;
            let nc = 150 + g.below(250) as usize;
            let density = pick(&mut g, &[0.3, 0.5, 0.8]);
            let mut a = vec![vec![0.0; nc]; nr];
            for row in a.iter_mut() {
                for v in row.iter_mut() {
                    if (g.below(1000) as f64) < density * 1000.0 {
                        *v = e_value(&mut g);
                    }
                }
            }
            let mut lp = dense_lp(&a);
            if (lp.a_matrix_.value_.len() as f64) < 30808.0 {
                continue;
            }
            lp.set_matrix_dimensions();
            for strategy in [1i64, 2] {
                if select_solver(&lp, strategy as HighsInt) != HighsSolverSelect::DualSimplex {
                    continue;
                }
                found += 1;
                let mut e = LEdge::new(0);
                e.option(8, 0);
                e.solver(b"choose");
                e.strategy(strategy);
                e.load(&lp, false);
                e.solve_lp(b"Solving a large LP");
                e.check(&mut t, next());
            }
        }
        eprintln!("    large LPs on which a fitted model chooses simplex: {found} in {tried} tried");
    }

    // 4. The assessment: an empty LP, no rows, no columns, all-zero costs,
    //    infinite bounds, extreme costs, bounds and matrix values,
    //    non-continuous columns with large bounds, small and large Hessian
    //    values, user scaling, the fragile ratios, and the MIP tolerances
    //    with and without solve_relaxation.
    {
        let base = small_lp(
            &[vec![1.0, 2.0, 0.0], vec![3.0, 1.0, 1.0]],
            &[-1.0, -2.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[4.0, inf, 3.0],
            &[-inf, 1.0],
            &[8.0, 9.0],
        );
        let none = (0, vec![0], Vec::new(), Vec::new());
        let mut models: Vec<AssessModel> = Vec::new();
        models.push(AssessModel { lp: lp_colwise(&[], &[], &[], &[], &[], &[0], &[], &[], false, b"empty"), integrality: vec![], hessian: none.clone() });
        models.push(AssessModel {
            lp: lp_colwise(&[1.0], &[0.0], &[1.0], &[], &[], &[0, 0], &[], &[], false, b"no rows"),
            integrality: vec![],
            hessian: none.clone(),
        });
        models.push(AssessModel {
            lp: lp_colwise(&[], &[], &[], &[0.0], &[1.0], &[0], &[], &[], false, b"no columns"),
            integrality: vec![],
            hessian: none.clone(),
        });
        let variants: Vec<(f64, f64, f64, f64)> = vec![
            (1.0, 1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0, 1.0),
            (1e-7, 1.0, 1.0, 1.0),
            (1e9, 1.0, 1.0, 1.0),
            (1.0, 1e-6, 1.0, 1.0),
            (1.0, 1e8, 1.0, 1.0),
            (1.0, 1.0, 1e-7, 1.0),
            (1.0, 1.0, 1e9, 1.0),
            (1.0, 1.0, 1.0, 1e-8),
            (1.0, 1.0, 1.0, 1e9),
            (1e12, 1e12, 1e12, 1.0),
            (1e-12, 1e-12, 1e-12, 1.0),
        ];
        for &(c, b, r, m) in &variants {
            let mut lp = base.clone();
            lp.col_cost_.iter_mut().for_each(|v| *v *= c);
            lp.col_lower_.iter_mut().chain(lp.col_upper_.iter_mut()).for_each(|v| *v *= b);
            lp.row_lower_.iter_mut().chain(lp.row_upper_.iter_mut()).for_each(|v| *v *= r);
            lp.a_matrix_.value_.iter_mut().for_each(|v| *v *= m);
            models.push(AssessModel { lp: lp.clone(), integrality: vec![], hessian: none.clone() });
            models.push(AssessModel { lp: lp.clone(), integrality: vec![1, 0, 2], hessian: none.clone() });
            models.push(AssessModel { lp, integrality: vec![], hessian: diagonal_hessian(3, &[c * 1e-6, c, c * 1e7]) });
        }
        // Infinite bounds everywhere, and large integer bounds.
        let mut free = base.clone();
        free.col_lower_ = vec![-inf; 3];
        free.col_upper_ = vec![inf; 3];
        free.row_lower_ = vec![-inf, -inf];
        free.row_upper_ = vec![inf, inf];
        models.push(AssessModel { lp: free, integrality: vec![], hessian: none.clone() });
        let mut big_int = base.clone();
        big_int.col_upper_ = vec![2e5, 3.0, 1e-5];
        models.push(AssessModel { lp: big_int.clone(), integrality: vec![1, 1, 1], hessian: none.clone() });
        models.push(AssessModel { lp: big_int, integrality: vec![1, 0, 4], hessian: none.clone() });
        // Free column singletons in equality rows: effective costs differ.
        let effective = lp_colwise(
            &[1e7, 1.0, 1e-6],
            &[-inf, 0.0, 0.0],
            &[inf, 10.0, 10.0],
            &[1.0, 0.0],
            &[1.0, 5.0],
            &[0, 1, 3, 4],
            &[0, 0, 1, 1],
            &[1.0, 1e-3, 2.0, 1.0],
            false,
            b"effective",
        );
        models.push(AssessModel { lp: effective.clone(), integrality: vec![], hessian: none.clone() });
        models.push(AssessModel { lp: effective, integrality: vec![0, 1, 0], hessian: none.clone() });
        let option_sets: [&[(i64, i64)]; 6] = [&[], &[(10, 3)], &[(11, -4)], &[(10, -2), (11, 5)], &[(6, 1)], &[(6, 0)]];
        for (k, m) in models.iter().enumerate() {
            for (s, set) in option_sets.iter().enumerate() {
                if s > 0 && (k + s) % 3 != 0 {
                    continue;
                }
                let mut e = LEdge::new(0);
                for &(key, v) in set.iter() {
                    e.option_8a(key, |one| {
                        one.i(v);
                    });
                }
                if s == 5 {
                    e.option_d(4, 1e-9);
                    e.option_8a(7, |one| {
                        one.d(1e-10);
                    });
                }
                e.op(|one| encode_assess(one, m));
                e.check(&mut t, next());
            }
        }
    }

    // 5. checkOptimality: optimal, semi-variable infeasibilities, primal
    //    and dual infeasibilities (and a count of -1); useHipo for each
    //    option and solver value, with centring; solveQp with a Hessian of
    //    the wrong dimension.
    {
        let cases: [(i64, i64, i64); 6] = [(0, 0, 0), (0, -1, 0), (0, 0, 2), (3, 0, 0), (2, 4, 1), (0, 1, 0)];
        for (k, &(np, nd, ns)) in cases.iter().enumerate() {
            let mut e = LEdge::new(0);
            e.load(&feasible, false);
            e.solve_lp(b"LP");
            let solver_type: &[u8] = [&b"LP"[..], b"QP", b"MIP"][k % 3];
            e.op(|one| {
                one.i(19).s(solver_type).i(1).i(np).d(1e-3).d(2.5).i(nd).d(0.25).d(1e10).i(ns).d(3.0).d(-0.0);
            });
            e.op(|one| {
                one.i(19).s(solver_type).i(0);
            });
            e.check(&mut t, next());
        }
        for solver in [&b"simplex"[..], b"choose", b"ipm", b"ipx", b"hipo"] {
            for centring in [0, 1] {
                let mut e = LEdge::new(0);
                e.solver(solver);
                e.option_8a(8, |one| {
                    one.s(solver);
                });
                e.option_8a(9, |one| {
                    one.s(if solver == b"ipx" { b"ipx" } else { b"choose" });
                });
                e.option_8a(3, |one| {
                    one.i(centring);
                });
                for which in 0..3 {
                    e.op(|one| {
                        one.i(20).i(which).i(which % 2);
                    });
                }
                e.check(&mut t, next());
            }
        }
        for dim in [0i64, 2, 5] {
            let mut e = LEdge::new(2);
            e.load(&feasible, false);
            e.op(|one| encode_hessian(one, &diagonal_hessian(dim, &vec![1.0; dim as usize])));
            e.check(&mut t, next());
        }
    }
    for (class, n) in rejected.iter() {
        eprintln!("      rejected {n}: {class}");
    }
    report(&t, "solveLp edges");
}
