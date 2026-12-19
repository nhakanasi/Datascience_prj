"""Precompute CLAP text embeddings for FlexSED prompts it has none for.

FlexSED ships embeddings of its 456 training labels (third_party/FlexSED/src/clap_embedding). This
writes the missing ones -- the fixed prompts in nvv/verify.py plus every FSD50K "other" label -- to
nvv/clap_embedding/ the same way (FlexSED's src/prepare_clap.py), so extraction needs no CLAP model.
Re-run it after adding a class or a source with new labels.

    python precompute_clap.py --clap laion/clap-htsat-unfused     # or a local directory
"""
import argparse

import torch
from transformers import AutoTokenizer, ClapTextModelWithProjection

from nvv import fsd50k
from nvv.config import load_config
from nvv.verify import EXTRA_EMBED_DIR, PROMPTS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clap", default="laion/clap-htsat-unfused", help="CLAP model: Hugging Face id or local directory")
    ap.add_argument("--config", default="config.toml")
    args = ap.parse_args()

    paths = load_config(args.config).paths
    prompts = set(PROMPTS)
    if (paths.fsd50k_dir / "metadata").is_dir():
        prompts |= {fsd50k.label_prompt(label) for clip in fsd50k.select(paths.fsd50k_dir) for label in clip["other_labels"]}
    have = {p.stem for d in (paths.flexsed_dir / "src" / "clap_embedding", EXTRA_EMBED_DIR) for p in d.glob("*.pt")}
    missing = sorted(prompts - have)
    print(f"{len(missing)} prompt(s) to embed: {missing}")
    if not missing:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.clap)
    model = ClapTextModelWithProjection.from_pretrained(args.clap).eval()
    EXTRA_EMBED_DIR.mkdir(exist_ok=True)
    with torch.inference_mode():
        for prompt in missing:
            tokens = tokenizer([f"The sound of {prompt}"], return_tensors="pt")  # FlexSED's training template
            torch.save(model(**tokens).text_embeds, EXTRA_EMBED_DIR / f"{prompt}.pt")


if __name__ == "__main__":
    main()
