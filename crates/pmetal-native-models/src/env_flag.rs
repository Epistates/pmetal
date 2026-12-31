//! Environment switches read once and cached for the life of the process.

macro_rules! env_flag {
    ($name:literal) => {{
        static FLAG: ::std::sync::OnceLock<bool> = ::std::sync::OnceLock::new();
        *FLAG.get_or_init(|| ::std::env::var_os($name).is_some())
    }};
}

/// Environment switch that defaults to **on** when unset, and is disabled by
/// `"0"`, `"false"`, `"no"`, or `"off"` (case-insensitively). Read once and
/// cached for the life of the process.
macro_rules! env_flag_default_on {
    ($name:literal) => {{
        static FLAG: ::std::sync::OnceLock<bool> = ::std::sync::OnceLock::new();
        *FLAG.get_or_init(|| match ::std::env::var_os($name) {
            None => true,
            Some(val) => {
                let s = val.to_string_lossy();
                !matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            }
        })
    }};
}

pub(crate) use env_flag;
pub(crate) use env_flag_default_on;

#[cfg(test)]
mod tests {
    const FLAG_NAME: &str = "PMETAL_TEST_NATIVE_DEFAULT_ON";

    fn probe_default_on() -> bool {
        env_flag_default_on!("PMETAL_TEST_NATIVE_DEFAULT_ON")
    }

    #[test]
    fn default_on_flag_respects_unset_and_opt_out_values() {
        if let Some(expect) = std::env::var_os("PMETAL_TEST_NATIVE_EXPECT") {
            let want = expect == "1";
            assert_eq!(probe_default_on(), want, "unexpected value for {FLAG_NAME}");
            return;
        }
        assert!(std::env::var_os(FLAG_NAME).is_none());
        assert!(probe_default_on());

        for (val, want) in [("0", "0"), ("false", "0"), ("FALSE", "0"), ("1", "1")] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env("PMETAL_TEST_NATIVE_EXPECT", want)
                .env(FLAG_NAME, val)
                .args([
                    "--exact",
                    "env_flag::tests::default_on_flag_respects_unset_and_opt_out_values",
                ])
                .status()
                .unwrap();
            assert!(status.success(), "subprocess failed for {FLAG_NAME}={val}");
        }
    }
}
