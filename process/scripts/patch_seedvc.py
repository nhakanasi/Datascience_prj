#!/usr/bin/env python3
"""Reconcile the vendored Seed-VC checkout with the huggingface_hub we actually install.

Seed-VC's `modules/bigvgan/bigvgan.py` copied `_from_pretrained` from NVIDIA's BigVGAN, which
was written against huggingface_hub < 0.26: it declares `proxies` and `resume_download` as
*required* keyword-only parameters and forwards them to `hf_hub_download`. Both were removed
from the hub API (deprecated in 0.26, gone in 1.x), so on huggingface_hub 1.x the mixin no
longer passes them and the call dies before a single row converts:

    TypeError: BigVGAN._from_pretrained() missing 2 required keyword-only arguments:
               'proxies' and 'resume_download'

Pinning huggingface_hub < 1.0 instead would drag transformers and the NISQA extra backwards
for one stale signature in one vendored file, so patch the file. `third_party/` is gitignored
and re-cloned by `scripts/prepare.sh`, which is why this lives here and runs from there.

Idempotent: re-running on an already-patched (or already-fixed upstream) checkout is a no-op.
"""

from __future__ import annotations

import sys
from pathlib import Path

TARGET = Path("third_party/seed-vc/modules/bigvgan/bigvgan.py")

# Give the two dead parameters defaults rather than deleting them, so the file still accepts
# an older hub that does pass them.
SIGNATURE = (
    "            proxies: Optional[Dict],\n"
    "            resume_download: bool,\n",
    "            proxies: Optional[Dict] = None,\n"
    "            resume_download: bool = False,\n",
)
# ...but never forward them: hf_hub_download has no such parameters any more.
FORWARD = (
    "                proxies=proxies,\n"
    "                resume_download=resume_download,\n",
    "",
)


def main() -> int:
    if not TARGET.is_file():
        print(f"warning: {TARGET} not found — nothing to patch")
        return 0

    src = original = TARGET.read_text(encoding="utf-8")
    for old, new in (SIGNATURE, FORWARD):
        src = src.replace(old, new)

    if src == original:
        print(f"{TARGET} already compatible")
        return 0

    TARGET.write_text(src, encoding="utf-8")
    print(f"patched {TARGET} for huggingface_hub >= 1.0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
