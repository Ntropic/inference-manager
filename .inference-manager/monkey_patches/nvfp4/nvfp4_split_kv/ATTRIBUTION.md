# Attribution

Source: [FlashInfer PR #4993](https://github.com/flashinfer-ai/flashinfer/pull/4993),
commit `3baba26f41ac6fec30cbe20dc525954123e4f4a0`.
Copyright (c) 2023 by FlashInfer team. License: Apache-2.0 ([LICENSE](LICENSE)).

Modified by inference-manager: adapt the shape guard to FlashInfer 0.7's
device-aware predicate; allow symmetric heads up to 256 on SM120 while retaining
the caller's explicit disable option and guards for other shapes/devices.

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
