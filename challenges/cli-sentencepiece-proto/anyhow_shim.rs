//! Minimal std-only stand-in for the `anyhow` crate, just wide enough for the
//! SentencePiece reader: `Result`, `Error`, `anyhow!`, `bail!` and `?`
//! conversion from any `std::error::Error`.
//!
//! It mirrors the real crate's allocation behavior where it matters: a literal
//! message without arguments is stored as a `&'static str`, a formatted message
//! is one `String`, and every `Error` is one boxed representation.
use std::error::Error as StdError;
use std::fmt::{self, Debug, Display};

/// `Result` with `Error` as the default error type.
pub type Result<T, E = Error> = core::result::Result<T, E>;

enum Repr {
    Static(&'static str),
    Message(String),
    Source(Box<dyn StdError + Send + Sync + 'static>),
}

/// A boxed, type-erased error.
pub struct Error {
    repr: Box<Repr>,
}

impl Error {
    /// An error holding only a displayable message.
    pub fn msg<M>(message: M) -> Self
    where
        M: Display + Debug + Send + Sync + 'static,
    {
        Self {
            repr: Box::new(Repr::Message(message.to_string())),
        }
    }

    #[doc(hidden)]
    pub fn from_static(message: &'static str) -> Self {
        Self {
            repr: Box::new(Repr::Static(message)),
        }
    }

    #[doc(hidden)]
    pub fn from_string(message: String) -> Self {
        Self {
            repr: Box::new(Repr::Message(message)),
        }
    }
}

impl<E> From<E> for Error
where
    E: StdError + Send + Sync + 'static,
{
    fn from(error: E) -> Self {
        Self {
            repr: Box::new(Repr::Source(Box::new(error))),
        }
    }
}

impl Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &*self.repr {
            Repr::Static(message) => f.write_str(message),
            Repr::Message(message) => f.write_str(message),
            Repr::Source(source) => Display::fmt(source, f),
        }
    }
}

impl Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &*self.repr {
            Repr::Static(message) => Debug::fmt(message, f),
            Repr::Message(message) => Debug::fmt(message, f),
            Repr::Source(source) => Debug::fmt(source, f),
        }
    }
}

#[doc(hidden)]
pub mod __private {
    use super::Error;
    pub use core::result::Result::Err;

    /// A literal without arguments allocates no message; anything else formats
    /// into one `String`.
    pub fn format_err(args: core::fmt::Arguments<'_>) -> Error {
        match args.as_str() {
            Some(message) => Error::from_static(message),
            None => Error::from_string(std::fmt::format(args)),
        }
    }
}

/// Construct an `Error` from a literal, an error value or a format string.
#[macro_export]
macro_rules! anyhow {
    ($msg:literal $(,)?) => {
        $crate::__private::format_err(::core::format_args!($msg))
    };
    ($err:expr $(,)?) => {
        $crate::Error::msg($err)
    };
    ($fmt:expr, $($arg:tt)*) => {
        $crate::Error::from_string(::std::format!($fmt, $($arg)*))
    };
}

/// Return early with an `Error`.
#[macro_export]
macro_rules! bail {
    ($msg:literal $(,)?) => {
        return $crate::__private::Err($crate::anyhow!($msg))
    };
    ($err:expr $(,)?) => {
        return $crate::__private::Err($crate::anyhow!($err))
    };
    ($fmt:expr, $($arg:tt)*) => {
        return $crate::__private::Err($crate::anyhow!($fmt, $($arg)*))
    };
}
