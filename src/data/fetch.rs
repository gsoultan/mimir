// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mimir, a machine learning framework,
// created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

//! Fetches the files of public data sets.

use crate::error::{Result, StatError};
use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, Stdio};

/// The files of MNIST and their SHA-256.
const MNIST: [(&str, &str); 4] = [
    (
        "train-images-idx3-ubyte",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    ),
    (
        "train-labels-idx1-ubyte",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    ),
    (
        "t10k-images-idx3-ubyte",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    ),
    (
        "t10k-labels-idx1-ubyte",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
];

/// Where they are.
const MIRRORS: [&str; 2] = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
];

/// Downloads those of MNIST's four files that `dir` lacks, which it makes if
/// it is not there, for [`mnist`](super::mnist) to read. A file is kept only
/// if its SHA-256 is the one expected.
///
/// The program `curl` does the download: macOS, Windows and most of Linux
/// have it.
///
/// # Errors
///
/// [`StatError::Io`] if the directory cannot be written, there is no `curl`,
/// or no mirror answers within ten minutes, and
/// [`StatError::InvalidParameter`] if what they send is not the file.
pub fn download_mnist(dir: impl AsRef<Path>) -> Result<()> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)?;
    for (name, sum) in MNIST {
        let path = dir.join(format!("{name}.gz"));
        if path.exists() || dir.join(name).exists() {
            continue;
        }
        let part = dir.join(format!("{name}.gz.{}", std::process::id()));
        let mut got = Err(StatError::Io(ErrorKind::NotFound));
        for mirror in MIRRORS {
            got = fetch(&format!("{mirror}{name}.gz"), &part, sum);
            if got.is_ok() {
                break;
            }
        }
        let kept = got.and_then(|()| Ok(std::fs::rename(&part, &path)?));
        if kept.is_err() {
            // What is left of it is of no use, if it is there at all.
            let _ = std::fs::remove_file(&part);
        }
        kept?;
    }
    Ok(())
}

/// Saves `url` at `path` if its SHA-256 is `sum`.
fn fetch(url: &str, path: &Path, sum: &str) -> Result<()> {
    let done = Command::new("curl")
        .args(["--fail", "--silent", "--location", "--proto", "=https"])
        .args(["--connect-timeout", "30", "--max-time", "600"])
        .args(["--max-filesize", "67108864", "--output"])
        .arg(path)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if !done.success() {
        return Err(StatError::Io(ErrorKind::HostUnreachable));
    }
    if sha256(&std::fs::read(path)?) != sum {
        return Err(StatError::InvalidParameter(
            "what was downloaded is not the file expected",
        ));
    }
    Ok(())
}

/// The SHA-256 of `b` (FIPS 180-4), in lowercase hexadecimal.
fn sha256(b: &[u8]) -> String {
    // The first 32 bits after the point of the roots of the first primes.
    let primes = (2u32..).filter(|n| (2..*n).all(|d| n % d != 0));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bits = |v: f64| (v.fract() * 4_294_967_296.0) as u32;
    let mut h = [0u32; 8];
    let mut k = [0u32; 64];
    for (i, (k, p)) in k.iter_mut().zip(primes).enumerate() {
        *k = bits(f64::from(p).cbrt());
        if let Some(h) = h.get_mut(i) {
            *h = bits(f64::from(p).sqrt());
        }
    }
    let mut block = |b: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (w, b) in w.iter_mut().zip(b.as_chunks::<4>().0) {
            *w = u32::from_be_bytes(*b);
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let x = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let y = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = (w[i - 16].wrapping_add(x))
                .wrapping_add(w[i - 7])
                .wrapping_add(y);
        }
        let mut s = h;
        for (w, k) in w.iter().zip(&k) {
            let [a, b, c, d, e, f, g, last] = s;
            let t = (e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(last)
                .wrapping_add(*w)
                .wrapping_add(*k);
            let u = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            s = [t.wrapping_add(u), a, b, c, d.wrapping_add(t), e, f, g];
        }
        for (h, s) in h.iter_mut().zip(s) {
            *h = h.wrapping_add(s);
        }
    };
    let (blocks, rest) = b.as_chunks::<64>();
    blocks.iter().for_each(&mut block);
    let mut end = rest.to_vec();
    end.push(0x80);
    while end.len() % 64 != 56 {
        end.push(0);
    }
    end.extend((8 * b.len() as u64).to_be_bytes());
    end.as_chunks::<64>().0.iter().for_each(&mut block);
    h.iter().map(|v| format!("{v:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The digests of FIPS 180-2's examples.
    #[test]
    fn digests_are_the_published_ones() {
        let long = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        for (b, want) in [
            (
                "",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                "abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                long,
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ] {
            assert_eq!(sha256(b.as_bytes()), want);
        }
        let million = sha256(&vec![b'a'; 1_000_000]);
        assert_eq!(
            million,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn files_that_are_there_are_not_fetched() {
        let dir = std::env::temp_dir().join(format!("mimir-mnist-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, (name, _)) in MNIST.iter().enumerate() {
            let end = if i % 2 == 0 { "" } else { ".gz" };
            std::fs::write(dir.join(format!("{name}{end}")), [i as u8]).unwrap();
        }
        download_mnist(&dir).unwrap();
        for (i, (name, _)) in MNIST.iter().enumerate() {
            let end = if i % 2 == 0 { "" } else { ".gz" };
            assert_eq!(
                std::fs::read(dir.join(format!("{name}{end}"))).unwrap(),
                [i as u8]
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
