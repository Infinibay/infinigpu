# Authoritative qualification gates

These six IDs are the only public claim gates. A claim is enabled only by a closed,
SHA-256-verifiable bundle whose `result.json` is `PASS`. `FAIL` and `INFRA_ERROR`
never enable a claim.

| ID | Required evidence | Current repository evidence |
|---|---|---|
| `IG-G0-REPRO` | Clean commit SHA, `Cargo.lock` hash, kernel, QEMU, firmware/driver, allowlisted environment, exact commands, raw outputs, timings, manifest and hashes | Host-only CI validates the evidence machinery; no target-system claim |
| `IG-H1-KMS2D` | Guest KMS desktop reaches the client, hardware renderer/activity and graphical oracle in one bundle | Not bundled: **INFRA** |
| `IG-H1-VK3D` | Wayland `vkcube` and the owned 3D scene reach the client with hardware renderer/activity and correct-frame oracle; adversarial wire corpus rejected before partial execution | Not bundled: **INFRA** |
| `IG-H2-SHARED` | Two simultaneous VMs identify one shared broker/ledger/scheduler, admission, quotas, fairness, and failed-VM impact below two seconds | Not bundled: **INFRA**; best effort, no physical-isolation SLA |
| `IG-P60-CADENCE` | Five valid fixed-profile bundles with fresh frames, deadlines, drops and queue depth meeting the 60 Hz threshold | No five-bundle set: **INFRA**, no 60 FPS claim |
| `IG-P60-LATENCY` | Same five bundles include input→display samples and declared percentile thresholds | No five-bundle set: **INFRA**, no low-latency claim |

## Fixed initial certification profile

Linux guest and client, QEMU 10.1.5, NVIDIA RTX A5000 host, and the exact kernel,
firmware and NVIDIA driver recorded by `provenance.json`. AMD/Intel, Windows/D3D,
zero-copy, and complete Vulkan are outside this initial profile and require their own
repeated gates.

## Claim invalidation

Bundles are not portable across changes to the commit or `Cargo.lock`. Any ABI, guest
ICD, host replay, kernel, QEMU, firmware, or GPU-driver change requires repeating the
relevant gate. Reviewers must run the bundle verifier before following a bundle link;
a missing, extra, symlinked, or digest-mismatched artifact invalidates it.
