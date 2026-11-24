# FA2 output handoff experiment

Local hypothesis, not a verified upstream fix. FlashInfer 0.7.0.post1 only.
Adds a memory clobber to `stmatrix_m8n8x4` and a warp barrier before
`write_o_reg_gmem` reads the matrix-store output from shared memory.
No host/device-wide synchronization, input scans, or tensor recording.

Uses a private source overlay/JIT cache, bypassing precompiled providers.
Removing the patch and restarting the backend restores the original path.
Test with the unchanged request pair and diagnostic checks disabled.
