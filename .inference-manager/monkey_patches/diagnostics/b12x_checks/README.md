# Targeted B12x checks (local diagnostics)

Opt-in checks around vLLM 0.31 / FlashInfer 0.7.0.post1 B12x MLP `down_proj`
calls. No tensor recording, replay dumps, or per-call log files.
When `INFERENCE_MANAGER_B12X_CHECKS_MARKER` names a file, checks start only
while that file exists. The exact-pair replay creates it before request 2;
without this setting, checks apply immediately.
Successful checks are silent. Original quantization and GEMM still execute;
the separate `b12x_cpasync` experiment can select the alternative load path.

Before quantization: check activation storage, dtype and finite values, and
the positive finite scalar global scale. Before GEMM: check actual operand
shapes, compact layouts, matching devices, pointer alignment, owning storage
ranges, and padded 128x4 scale-buffer capacity. Check logically used FP8 block
scales for finite nonnegative values (zero is valid); ignore unused swizzled
padding. Scalar alpha must be finite and positive. At the compiled launch,
check scale dimensions and all six tensor pointers against validated operands.
Synchronize before and after GEMM, and check produced output for NaN/Inf.

On failure print one `[b12x-checks]` record containing layer, call number, phase,
M/N/K dimensions, selected tactic, available kernel symbols, shapes/strides and
address ranges. Invalid values include at most eight indices, addresses and
values. Then raise; do not continue with invalid inputs. `entry_sync` indicates
a failure predating this projection; `kernel_entry_sync` precedes GEMM after
validation, and `kernel_launch` / `kernel_sync` bracket the GEMM itself.

Select this directory only on the diagnostic model. Disable FlashInfer
autotuning (`kernel-config.enable_flashinfer_autotune: false`), otherwise its
synthetic profiling inputs are deliberately rejected. Use eager execution,
async scheduling off and CUDA launch blocking for localization. This patch
does not enable Compute Sanitizer or compiler recording and does not change
the model's MTP, cache or scheduling settings itself.

Value checks use bounded temporary GPU tensors and add substantial overhead,
but copy only offending scalar examples to CPU. A process killed before Python
can catch an error may lack a report. Metadata checks cannot see addresses
computed internally by the GPU kernel. Every FP4 nibble is a valid finite
encoding, so wrong-but-valid data is undetectable by a range check. Finite
output is not a numerical-equivalence proof or an exclusion of driver/hardware
failures. Remove this directory from the model's patches to disable.
