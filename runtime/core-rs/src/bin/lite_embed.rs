//! `lite-embed` binary entrypoint.

use std::process::ExitCode;

fn main() -> ExitCode {
    match lite_core_rs::cli::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("[lite-embed] error: {msg}");
            ExitCode::FAILURE
        }
    }
}
