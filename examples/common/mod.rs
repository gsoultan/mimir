//! What the examples share: options of the form `key=value`.
#![allow(dead_code)]

use std::str::FromStr;

/// The words of the command line, and its `key=value` options.
pub struct Options {
    pub words: Vec<String>,
    pairs: Vec<(String, String)>,
}

impl Options {
    pub fn read() -> Self {
        let (mut words, mut pairs) = (Vec::new(), Vec::new());
        for arg in std::env::args().skip(1) {
            match arg.split_once('=') {
                Some((key, value)) => pairs.push((key.to_owned(), value.to_owned())),
                None => words.push(arg),
            }
        }
        Self { words, pairs }
    }

    /// The word at `i`, or an empty one.
    pub fn word(&self, i: usize) -> &str {
        self.words.get(i).map_or("", String::as_str)
    }

    /// The value of `key`, or `or` if it is not there. Ends the program if it
    /// is not such a value.
    pub fn get<T: FromStr>(&self, key: &str, or: T) -> T {
        match self.pairs.iter().rev().find(|(k, _)| k == key) {
            Some((_, v)) => v.parse().unwrap_or_else(|_| {
                eprintln!("{key}={v} is not a value that it takes");
                std::process::exit(2)
            }),
            None => or,
        }
    }
}
