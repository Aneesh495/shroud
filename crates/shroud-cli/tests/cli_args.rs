use std::path::PathBuf;
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_shroud"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn help_flags_print_usage_and_succeed() {
    for arg in ["--help", "-h", "help"] {
        let output = bin().arg(arg).output().expect("run shroud");
        assert!(output.status.success(), "{arg}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("Usage:"), "{stdout}");
    }
}

#[test]
fn bench_rejects_a_missing_shader_directory() {
    let missing = repo_root().join("no-such-shader-dir");
    let output = bin().arg("bench").arg(&missing).output().expect("run shroud");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("shader directory does not exist"),
        "{stderr}"
    );
    assert!(stderr.contains("no-such-shader-dir"), "{stderr}");
}

#[test]
fn bench_rejects_a_file_instead_of_a_directory() {
    let file = repo_root().join("Cargo.toml");
    let output = bin().arg("bench").arg(&file).output().expect("run shroud");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("shader directory does not exist"), "{stderr}");
}

#[test]
fn extra_arguments_are_rejected() {
    let output = bin()
        .args(["validate", "shaders", "--bogus"])
        .current_dir(repo_root())
        .output()
        .expect("run shroud");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unexpected argument: --bogus"), "{stderr}");
}
