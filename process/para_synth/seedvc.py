"""Seed-VC: re-voice the VocalSound clip into the speaker's own timbre.

Diagram node: "SeedVC v1". Ported from notebook45ee5319ae.ipynb cells 2 (setup) and 25
(`run_seedvc`).

The seed-vc checkout is treated as read-only: this module imports from it and never edits
it, so it stays re-clonable and upgradable. Everything this pipeline needs on top of it --
loading the models once, repairing the vocoder load, bounding the reference length, caching
reference encodings -- lives here.

Three things are done differently from the checkout's `inference.py` CLI:

1. **The models are loaded once per process.** Shelling out per clip reloaded the DiT,
   BigVGAN, Whisper and CAM++ every time -- tens of seconds and several GB of allocator
   churn to convert a one-second event.
2. **BigVGAN's weights are loaded properly.** See `_load_bigvgan`.
3. **The reference is bounded by `ref_max_s`.** See `SeedVCEngine.convert`.

All weights are read from local directories named in `SeedVCConfig`. This server has no
outbound network, so nothing here may fall back to a HuggingFace download.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import warnings
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import contextlib
import io
import logging

logging.getLogger("transformers.models.whisper.feature_extraction_whisper").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*sampling_rate.*")
warnings.filterwarnings("ignore", message=".*min value.*")
warnings.filterwarnings("ignore", message=".*max value.*")
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TQDM_DISABLE"] = "1"

from para_synth.config import SeedVCConfig

SEEDVC_GIT_URL = "https://github.com/Plachtaa/seed-vc.git"

# How many encoded references to keep. Each is a few MB (an 80-bin mel plus a 512-wide
# condition over the reference frames), and rows are grouped by speaker often enough that
# a small cache pays for itself.
REF_CACHE_SIZE = 8


# `load_models()` upstream builds its model paths itself and downloads them from the Hub.
# This pipeline needs the offline variant, whose `load_models()` reads them off `args`.
OFFLINE_ARGS = ("checkpoint", "config", "campplus_path", "bigvgan_dir", "whisper_dir")


def _import_seedvc(repo_dir: Path):
    """Import the seed-vc checkout's `inference` module without modifying the checkout.

    seed-vc's own modules (`modules.commons`, `modules.bigvgan`, ...) resolve relative to
    the checkout root, so the root has to be on sys.path before the import and has to stay
    there -- the module imports more of its own package lazily, inside load_models().
    """
    repo_dir = Path(repo_dir).resolve()
    entry = repo_dir / "inference.py"
    if not entry.is_file():
        raise FileNotFoundError(
            f"no inference.py under seedvc.repo_dir ({repo_dir}). Clone it with "
            f"`git clone {SEEDVC_GIT_URL}` and point seedvc.repo_dir at the result."
        )

    # Checked before importing, because the failure it prevents is not obvious from where
    # it lands: stock seed-vc's load_models() ignores the paths passed to it and calls
    # hf_hub_download instead, so on this air-gapped server it dies somewhere inside the
    # Hub client with a network error that says nothing about the checkout being wrong.
    source = entry.read_text(encoding="utf-8", errors="replace")
    missing = [name for name in OFFLINE_ARGS if f"args.{name}" not in source]
    if missing:
        raise RuntimeError(
            f"{entry} is the stock seed-vc inference.py: its load_models() does not read "
            f"{', '.join(missing)} off args, so it would download from HuggingFace instead "
            f"of using the local weights this pipeline configures. Point seedvc.repo_dir at "
            f"the offline-patched checkout (the one whose CLI takes --bigvgan-dir, "
            f"--whisper-dir and --campplus-path)."
        )

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return importlib.import_module("inference")


def _load_bigvgan(bigvgan_dir: Path, device):
    """Build BigVGAN and load NVIDIA's checkpoint into it correctly.

    The checkout's offline loader drops every key ending `_g`/`_v` before loading, on the
    assumption that the checkpoint has no weight norm. It has: NVIDIA ships the generator
    with weight norm still applied, so each conv lives in a `weight_g`/`weight_v` pair and
    there is no plain `weight` key at all. That filter therefore deletes the entire
    generator, and the `strict=False` that follows hides it -- leaving every convolution at
    random init, which vocodes a perfectly good mel into full-length buzz with no error.

    So: load into the weight-normed model first, exactly as BigVGAN._from_pretrained does,
    and fall back to remove_weight_norm() only if the file really is a plain-`weight`
    export. Strictly in both branches -- a silent mismatch here is inaudible as an error
    and very audible as noise.
    """
    import torch
    from modules.bigvgan import bigvgan
    from modules.bigvgan.env import AttrDict

    bigvgan_dir = Path(bigvgan_dir)
    with open(bigvgan_dir / "config.json", "r") as f:
        h = AttrDict(json.load(f))
    model = bigvgan.BigVGAN(h)

    state = torch.load(bigvgan_dir / "bigvgan_generator.pt", map_location="cpu")
    state_dict = state["generator"] if "generator" in state else state
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model.remove_weight_norm()
        model.load_state_dict(state_dict)
    model.remove_weight_norm()  # no-op if already removed; faster inference
    return model.eval().to(device)


class ReferenceFeatures(NamedTuple):
    """Everything derived from the timbre reference. The source clip never affects it."""
    mel2: object
    style2: object
    prompt_condition: object
    F0_ori: object


class SeedVCEngine:
    """One loaded Seed-VC, converting any number of clips.

    Construction is cheap; the weights land on the GPU on the first `convert()` call, so
    building the engine for a batch that turns out to be fully cached costs nothing.
    """

    def __init__(self, cfg: SeedVCConfig):
        self.cfg = cfg
        self._inf = None
        self._models = None
        self._ref_cache: OrderedDict[tuple, ReferenceFeatures] = OrderedDict()

    # ---------------------------------------------------------------- loading

    def load(self) -> None:
        """Load the models now, so a bad checkout/config/environment fails here.

        Worth calling before the row loop. Everything this does — importing the checkout,
        reading five weight paths, reaching the GPU — fails for the whole run or not at
        all, so letting it happen inside a per-row `try` turns one fatal error into N
        identical "skipped" lines with the real cause buried in the first one.
        """
        self._load()

    def _load(self):
        if self._models is not None:
            return
        import torch

        cfg = self.cfg
        self._inf = _import_seedvc(cfg.repo_dir)
        fp16 = torch.cuda.is_available() if cfg.fp16 is None else cfg.fp16
        # load_models() reads a flat argparse Namespace; the backends this pipeline does
        # not use still have to be present as attributes, because it reads them before
        # branching on the config's declared vocoder and tokenizer.
        args = SimpleNamespace(
            checkpoint=str(cfg.checkpoint),
            config=str(cfg.dit_config),
            campplus_path=str(cfg.campplus_path),
            bigvgan_dir=str(cfg.bigvgan_dir),
            whisper_dir=str(cfg.whisper_dir),
            rmvpe_path=str(cfg.rmvpe_path) if cfg.rmvpe_path else None,
            f0_condition=cfg.f0_condition,
            fp16=fp16,
            hifigan_path=None, vocos_config=None, vocos_ckpt=None,
            hubert_dir=None, xlsr_dir=None,
        )
        loaded = self._inf.load_models(args)
        if len(loaded) != 7:
            # The checkout is patched locally rather than pinned, so its return shape is an
            # assumption worth stating: a bare "too many values to unpack" here would send
            # someone hunting through para_synth for a bug that lives in the other repo.
            raise RuntimeError(
                f"{Path(cfg.repo_dir) / 'inference.py'}: load_models() returned "
                f"{len(loaded)} values, expected 7 (model, semantic_fn, f0_fn, vocoder, "
                f"campplus, to_mel, mel_fn_args). The checkout has diverged from what "
                f"para_synth/seedvc.py unpacks — reconcile the two."
            )
        model, semantic_fn, f0_fn, _vocoder, campplus, to_mel, mel_args = loaded

        # The vocoder load_models() just built is discarded and rebuilt here -- see
        # _load_bigvgan. Redundant when the checkout already loads BigVGAN correctly, and
        # the ~2s it costs once per run buys the guarantee that this pipeline produces
        # speech rather than buzz no matter which seed-vc checkout it is pointed at.
        vocoder = _load_bigvgan(cfg.bigvgan_dir, self._inf.device)

        self._fp16 = fp16
        self._models = SimpleNamespace(
            model=model, semantic_fn=semantic_fn, f0_fn=f0_fn, vocoder=vocoder,
            campplus=campplus, to_mel=to_mel, mel_args=mel_args,
        )

    # ------------------------------------------------------------- reference

    def _reference(self, target_path: Path) -> ReferenceFeatures:
        """Encode the timbre reference, reusing a recent encoding when one matches.

        Split out of the conversion because it is both the expensive half and the reusable
        half: a long reference is a full Whisper encode, a CAM++ pass and a length-regulator
        pass, none of which depend on the clip being converted.
        """
        import torch
        import torchaudio
        import librosa

        cfg = self.cfg
        m = self._models
        target_path = Path(target_path)
        stat = target_path.stat()
        key = (str(target_path), stat.st_mtime_ns, stat.st_size, cfg.ref_max_s)
        if key in self._ref_cache:
            self._ref_cache.move_to_end(key)
            return self._ref_cache[key]

        device = self._inf.device
        sr = m.mel_args["sampling_rate"]
        ref = librosa.load(str(target_path), sr=sr)[0]
        ref = torch.tensor(ref[:int(sr * cfg.ref_max_s)]).unsqueeze(0).float().to(device)

        ref_16k = torchaudio.functional.resample(ref, sr, 16000)
        S_ori = m.semantic_fn(ref_16k)
        mel2 = m.to_mel(ref.float())
        lengths2 = torch.LongTensor([mel2.size(2)]).to(mel2.device)

        feat2 = torchaudio.compliance.kaldi.fbank(
            ref_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = m.campplus(feat2.unsqueeze(0))

        F0_ori = None
        if cfg.f0_condition:
            F0_ori = torch.from_numpy(m.f0_fn(ref_16k[0], thred=0.03)).to(device)[None]

        prompt_condition, _, _, _, _ = m.model.length_regulator(
            S_ori, ylens=lengths2, n_quantizers=3, f0=F0_ori)

        feats = ReferenceFeatures(mel2, style2, prompt_condition, F0_ori)
        self._ref_cache[key] = feats
        while len(self._ref_cache) > REF_CACHE_SIZE:
            self._ref_cache.popitem(last=False)
        return feats

    # ------------------------------------------------------------ conversion

    def convert(self, source_path: str | Path, target_path: str | Path, out_dir: Path) -> Path:
        """Re-voice `source_path` (the VocalSound clip) into `target_path`'s timbre.

        Thin wrapper: everything below runs under `no_grad`, which is not optional. This is
        pure inference, and seed-vc's own inference.py wraps the equivalent code in
        `@torch.no_grad()`. Without it every one of the 50 diffusion steps builds an
        autograd graph and keeps its activations alive for a backward pass that never
        comes -- and worse, it fails outright with "Inference tensors cannot be saved for
        backward" as soon as a tensor produced under `torch.inference_mode()` upstream
        (Whisper's encoder, CAM++) reaches a grad-tracking op here.
        """
        import torch

        self._load()
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._convert(source_path, target_path, out_dir)

    def _convert(self, source_path: str | Path, target_path: str | Path, out_dir: Path) -> Path:
        """The conversion itself. Only ever called from `convert`, inside `no_grad`.

        Returns the written wav, named as seed-vc's own CLI would name it so an output
        directory written by either path stays interchangeable.

        `ref_max_s` is the dominant cost lever here. The encoded reference is prepended to
        the source as a prompt, the DiT denoises the whole concatenation at every diffusion
        step, and the prompt region is then sliced off and thrown away. At the checkout's
        25s default a one-second event spends ~96% of its compute regenerating audio nobody
        reads. Attention is full and non-causal (the checkout calls `setup_caches` with
        `use_kv_cache=False`), so that cost is quadratic in the reference length.
        """
        import numpy as np
        import torch
        import torchaudio
        import librosa

        self._load()
        cfg, m = self.cfg, self._models
        device = self._inf.device
        source_path, target_path = Path(source_path), Path(target_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        mel2, style2, prompt_condition, F0_ori = self._reference(target_path)

        sr = m.mel_args["sampling_rate"]
        hop_length = m.mel_args["hop_size"]
        max_context_window = sr // hop_length * 30
        overlap_frame_len = 16
        overlap_wave_len = overlap_frame_len * hop_length

        source = librosa.load(str(source_path), sr=sr)[0]
        source = torch.tensor(source).unsqueeze(0).float().to(device)
        source_16k = torchaudio.functional.resample(source, sr, 16000)
        S_alt = self._semantic_chunked(source_16k)

        mel = m.to_mel(source.float())
        target_lengths = torch.LongTensor([int(mel.size(2) * cfg.length_adjust)]).to(mel.device)

        shifted_f0_alt = None
        if cfg.f0_condition:
            F0_alt = torch.from_numpy(m.f0_fn(source_16k[0], thred=0.03)).to(device)[None]
            log_f0_alt = torch.log(F0_alt + 1e-5)
            shifted_log_f0_alt = log_f0_alt.clone()
            # auto_f0_adjust and semi_tone_shift are both off for this pipeline (the CLI
            # was always invoked with False/0), so the reference median is never applied.
            shifted_f0_alt = torch.exp(shifted_log_f0_alt)

        cond, _, _, _, _ = m.model.length_regulator(
            S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt)

        max_source_window = max_context_window - mel2.size(2)
        if max_source_window <= 0:
            raise ValueError(
                f"seedvc.ref_max_s ({cfg.ref_max_s}s) leaves no room for the source inside "
                f"the model's 30s context window — lower it."
            )

        processed_frames = 0
        chunks: list[np.ndarray] = []
        previous_chunk = None
        while processed_frames < cond.size(1):
            chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
            is_last = processed_frames + max_source_window >= cond.size(1)
            cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
            with torch.autocast(device_type=device.type,
                                dtype=torch.float16 if self._fp16 else torch.float32):
                with contextlib.redirect_stdout(io.StringIO()):
                    vc_target = m.model.cfm.inference(
                        cat_condition,
                        torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                        mel2, style2, None, cfg.diffusion_steps,
                        inference_cfg_rate=cfg.cfg_rate,
                    )
                vc_target = vc_target[:, :, mel2.size(-1):]
            vc_wave = m.vocoder(vc_target.float()).squeeze()[None, :]

            if previous_chunk is None:
                if is_last:
                    chunks.append(vc_wave[0].cpu().numpy())
                    break
                chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            elif is_last:
                chunks.append(self._inf.crossfade(
                    previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len))
                break
            else:
                chunks.append(self._inf.crossfade(
                    previous_chunk.cpu().numpy(),
                    vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len))
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

        wave = torch.tensor(np.concatenate(chunks))[None, :].float()
        out_path = out_dir / (
            f"vc_{source_path.name.split('.')[0]}_{target_path.name.split('.')[0]}_"
            f"{cfg.length_adjust}_{cfg.diffusion_steps}_{cfg.cfg_rate}.wav"
        )
        torchaudio.save(str(out_path), wave.cpu(), sr)
        return out_path

    def _semantic_chunked(self, waves_16k):
        """Whisper-encode the source, in 30s windows with a 5s overlap if it is longer.

        The events this pipeline converts are ~1s, so the loop is a single pass in practice
        — it is kept because the class is not otherwise restricted to short sources.
        """
        import torch

        m = self._models
        if waves_16k.size(-1) <= 16000 * 30:
            return m.semantic_fn(waves_16k)

        overlap_s = 5
        parts, buffer, traversed = [], None, 0
        while traversed < waves_16k.size(-1):
            if buffer is None:
                chunk = waves_16k[:, traversed:traversed + 16000 * 30]
            else:
                chunk = torch.cat(
                    [buffer, waves_16k[:, traversed:traversed + 16000 * (30 - overlap_s)]],
                    dim=-1)
            S = m.semantic_fn(chunk)
            parts.append(S if traversed == 0 else S[:, 50 * overlap_s:])
            buffer = chunk[:, -16000 * overlap_s:]
            traversed += 30 * 16000 if traversed == 0 else chunk.size(-1) - 16000 * overlap_s
        return torch.cat(parts, dim=1)