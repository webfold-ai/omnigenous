//! `energy-sched`: the command line over `energy_sched::cli::run`. All logic lives in the library.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match energy_sched::cli::run(&args) {
        Ok(out) => print!("{out}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}
