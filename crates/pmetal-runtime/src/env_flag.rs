//! Environment switches read once.
//!
//! A forward pass or a decode step runs thousands of times a second, and
//! `std::env::var_os` takes the process-wide environment lock and walks the
//! environment on every call. A diagnostic switch is read at its first use and
//! kept: changing it afterwards has no effect, which is what a switch set in
//! the shell that starts the process needs.

/// Whether the environment variable `$name` is set, read on first use and
/// cached for the life of the process.
macro_rules! env_flag {
    ($name:literal) => {{
        static FLAG: ::std::sync::OnceLock<bool> = ::std::sync::OnceLock::new();
        *FLAG.get_or_init(|| ::std::env::var_os($name).is_some())
    }};
}
pub(crate) use env_flag;

#[cfg(test)]
mod tests {
    const NAME: &str = "PMETAL_TEST_ENV_FLAG_READ_ONCE";

    fn probe() -> bool {
        env_flag!("PMETAL_TEST_ENV_FLAG_READ_ONCE")
    }

    /// Reads the process environment at first call without mutating global env
    /// in a multi-threaded test runner.
    #[test]
    fn the_variable_is_read_once() {
        if std::env::var_os("PMETAL_TEST_ENV_FLAG_EXPECT_SET").is_some() {
            assert!(probe(), "child process with {NAME} set should read true");
            return;
        }
        assert!(std::env::var_os(NAME).is_none(), "unset {NAME}");
        assert!(!probe());

        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .env("PMETAL_TEST_ENV_FLAG_EXPECT_SET", "1")
            .env(NAME, "1")
            .args(["--exact", "env_flag::tests::the_variable_is_read_once"])
            .status()
            .unwrap();
        assert!(status.success(), "subprocess check failed: {status}");
        // Parent's OnceLock remains cached false even after subprocess ran.
        assert!(!probe());
    }
}
