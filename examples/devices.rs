//! Lists the devices that ferrostat can compute on (mimir's `tools/devices`).
//!
//! ```text
//! cargo run --release --example devices
//! ```

fn main() {
    for d in ferrostat::engine::devices() {
        println!("{d:?}");
    }
}
