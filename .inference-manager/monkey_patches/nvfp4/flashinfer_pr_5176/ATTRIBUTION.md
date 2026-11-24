# Attribution

Source: [FlashInfer PR #5176](https://github.com/flashinfer-ai/flashinfer/pull/5176).
Copyright (c) 2023 by FlashInfer team. License: Apache-2.0 ([LICENSE](LICENSE)).

Modified by inference-manager: backport the padded graph-CTA block-valid mask to
FlashInfer 0.7.0.post1, including the separate paged consumer header and POD
consumers. The adapter builds a private source/JIT overlay; installed upstream
files remain intact. These source and modification notes also appear in the
patch header.

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
