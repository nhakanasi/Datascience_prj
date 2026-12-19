"""Word-level forced alignment of NVS-38K captions with Qwen3-ForcedAligner (qwen-asr package)."""
import re

import torch
from qwen_asr import Qwen3ForcedAligner

TAG_RE = re.compile(r"\[([a-z_]+)\]")


class ForcedAligner:
    def __init__(self, device, model_name):
        """`model_name`: Qwen/Qwen3-ForcedAligner-0.6B, a local directory or Hugging Face id."""
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = Qwen3ForcedAligner.from_pretrained(model_name, dtype=dtype, device_map=device)

    def words(self, wav16, text, language):
        """[(word, start_s, end_s)] for each alignment word of `text` (CJK: one per character)."""
        result = self.model.align(audio=(wav16, 16000), text=text, language=language)[0]
        return [(item.text, item.start_time, item.end_time) for item in result]

    def tag_gap(self, wav16, caption, language):
        """(start_s, end_s, tag): the gap between the aligned words around the single tag in `caption`,
        or a string reason when there is not exactly one tag. `language`: e.g. "Chinese", "English"."""
        tags = TAG_RE.findall(caption)
        if len(tags) != 1:
            return f"tag_count_{len(tags)}"
        before, after = TAG_RE.split(caption.replace("<B>", "").replace("</B>", ""), maxsplit=1)[::2]
        # The aligner's own word split, so word indices line up with its output.
        n_before = len(self.model.aligner_processor.encode_timestamp(before, language)[0])
        duration = len(wav16) / 16000
        # The space keeps the words on either side of the tag from merging.
        words = self.words(wav16, f"{before} {after}", language) if before.strip() or after.strip() else []
        start = words[n_before - 1][2] if n_before else 0.0
        end = words[n_before][1] if n_before < len(words) else duration
        return start, end, tags[0]
