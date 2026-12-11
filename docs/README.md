# highs-rust documentation

## Start here

- [../README.md](../README.md): what the port is, what works, and how to use it.
- [implementation-context.md](implementation-context.md): the embedding guide, covering the public types, where the port stops, the options to set, the hazards and the port-only options.
- [../PLAN.md](../PLAN.md): the authoritative plan. It covers what "exact" means, the translation rules, how a layer is verified, the 15 phases and the hazard register (H1–H72).
- [completion-plan.md](completion-plan.md): status of the phases, and the plan for Phases 9–15.

## Consumers

- [lp-ip-craft-plan.md](lp-ip-craft-plan.md): how LP-IP-craft takes up the port. This is the plan of 9 December 2026; its status note says what has happened since.

## Work logs

One log per phase, with scope, findings, gates, mutants and sign-off:

| Log | Phase |
|---|---|
| [logs/phase1.md](logs/phase1.md) | 1: the oracle, reference builds and scalar kernels |
| [logs/phases2-4.md](logs/phases2-4.md) | 2–4: containers, data model, options, logging, file I/O |
| [logs/phase5.md](logs/phase5.md) | 5: LP and model utilities |
| [logs/phase6.md](logs/phase6.md) | 6: basis factorisation |
| [logs/phase7.md](logs/phase7.md) | 7: simplex |
| [logs/phase8.md](logs/phase8.md) | 8: the LP driver and the `highs` program |

Phases 9–11 are recorded as checkpoints, and the completion plan has a review section for each:

- [checkpoints/mip-basiclu-2026-12-10.md](checkpoints/mip-basiclu-2026-12-10.md): BasicLU (10a), the MIP data structures (11a) and the first MIP presolve prefix (9b).
- [checkpoints/serial-mip-2026-12-11/](checkpoints/serial-mip-2026-12-11/): IPX centring (10b), the serial MIP backend (11b) and more MIP presolve passes. This includes the checkpoint and continuation logs, the evidence hashes, and the deferred probing-credit patch.

## Performance

- [performance/kernel-campaign-60-plan.md](performance/kernel-campaign-60-plan.md) and [performance/kernel-campaign-60-log.md](performance/kernel-campaign-60-log.md): 60 kernel trials, two kept. Every speed change keeps results identical to the reference.
- [performance/sibling-reoptimization-log.md](performance/sibling-reoptimization-log.md): warm node LPs across siblings, behind the port-only option `rust_node_reoptimization`.

## Upstream

[upstream/](upstream/) holds drafts of bug reports for HiGHS v1.16.1 (H23–H72). Each was found by the gates and verified against the unmodified library; several include reproducers. None has been filed.

## Inventory

[inventory/](inventory/) holds generated data:

- the `#include` graph and dependency levels;
- C++ lines per phase;
- the option and info tables of both widths.
