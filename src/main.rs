use k5t::{print_ledger, run_bench, K5tCfg};
use std::env;

fn print_help(prog: &str) {
    println!(
        "Usage: {} [options]\n\
         \x20 --ledger       Print exact 5T parameter & 4-bit MXFP4 / 25 GB ledger\n\
         \x20 --bench        Run synthetic 4-bit MXFP4 5T MoE benchmark\n\
         \x20 --tiles N      Number of physical 4-bit expert tiles in RAM (default: 4)\n\
         \x20 --experts N    Number of routed expert executions (default: 8)\n\
         \x20 --help         Show this help",
        prog
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut do_ledger = false;
    let mut do_bench = false;
    let mut n_tiles = 4usize;
    let mut n_experts = 8usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ledger" => do_ledger = true,
            "--bench" => do_bench = true,
            "--tiles" if i + 1 < args.len() => {
                i += 1;
                n_tiles = args[i].parse().unwrap_or(4);
            }
            "--experts" if i + 1 < args.len() => {
                i += 1;
                n_experts = args[i].parse().unwrap_or(8);
            }
            "--help" | "-h" => {
                print_help(&args[0]);
                return;
            }
            other => {
                eprintln!("Unknown option: {}", other);
                print_help(&args[0]);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if !do_ledger && !do_bench {
        do_ledger = true;
        do_bench = true;
    }

    let cfg = K5tCfg::default_5t();
    if do_ledger {
        print_ledger(&cfg);
    }
    if do_bench {
        run_bench(&cfg, n_tiles, n_experts);
    }
}
