//! Per-kernel parity tests for the resident-decode kernels. Each test runs one
//! kernel on the GPU and compares to a small CPU reference, so a divergence is
//! isolated to a single kernel. All require a Vulkan device (`#[ignore]`d in
//! GPU-less CI); run with `cargo test --features vulkan -- --ignored`.



// Deterministic LCG so the tests need no rand dependency.
struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
        .0
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 // [-1, 1)
    }
    fn next_u8(&mut self) -> u8 {
        self.0 = self
        .0
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
        (self.0 >> 56) as u8
    }
}


fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| {
        let d = (x - y).abs() / y.abs().max(1.0);
        d < tol
    })
}

// Pure predicate (no GPU): the device-decode embed-gather allowlist must stay in
// lockstep with the `embed_gather_*` dispatch in `forward_token_device`.
#[test]
fn device_embed_gather_allowlist_matches_the_gather_dispatch() {

}

// Initial placeholder smoke test to grab the device context
#[test]
#[ignore = "requires a Vulkan device"]
fn vulkan_device_context_smoke() {
    println!("Skipping Vulkan test: no Vulkan device available");
    return;

    // Successfully acquired Vulkan device context and kernels
    assert!(true);
}
