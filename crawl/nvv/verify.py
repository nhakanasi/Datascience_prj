"""Clip verification: FlexSED open-vocabulary event confirmation and ASR-based speech-overlap detection."""
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

FLEXSED_CKPT_URL = "https://huggingface.co/Higobeatz/FlexSED/resolve/main/ckpts/flexsed_as.pt"
SED_WINDOW_S = 10.0  # FlexSED's input chunk length
# CLAP embeddings of prompts outside FlexSED's training labels, written by precompute_clap.py.
EXTRA_EMBED_DIR = Path(__file__).parent / "clap_embedding"
# FlexSED prompt for each output class (AudioSet label wording, which FlexSED answers best).
CLASS_PROMPTS = {
    "breathing": "Breathing",
    "burp": "Burping, eructation",
    "crying": "Crying, sobbing",
    "gasp": "Gasp",
    "grunt": "Grunt",
    "moan": "Wail, moan",
    "pant": "Pant",
    "screaming": "Screaming",
    "snoring": "Snoring",
    "yawn": "Yawn",
    "yell": "Shout",  # FlexSED barely answers "Yell" (FSD50K yell clips: median 0.03) but does its parent
}
# The original VocalSound categories, which this dataset must not duplicate.
VOCALSOUND_PROMPTS = ["Laughter", "Sigh", "Cough", "Throat clearing", "Sneeze", "Sniff"]
# VocalSound prompts a class's own sound triggers too, so they do not count against it:
# a yawn ends in a sigh-like exhale.
SHARED_PROMPTS = {"yawn": ["Sigh"]}
# FlexSED scores the specific AudioSet speech labels far higher than plain "Speech" (see Paratag's sed.py).
SPEECH_PROMPTS = [
    "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
    "Conversation", "Narration, monologue",
]
PROMPTS = list(CLASS_PROMPTS.values()) + VOCALSOUND_PROMPTS + SPEECH_PROMPTS + ["Music"]


class Posteriors(NamedTuple):
    probs: np.ndarray  # [len(prompts), frames]
    frame_s: float
    prompts: list


class TagConfirmer:
    """FlexSED frame posteriors for PROMPTS plus any extra prompts."""

    def __init__(self, flexsed_dir, ckpt, device):
        """Built like api.FlexSED.__init__ of the checkout at `flexsed_dir`, but with the checkpoint
        `ckpt` given (None = FLEXSED_CKPT_URL via the torch hub cache) and no CLAP model: prompts use
        precomputed CLAP embeddings, FlexSED's own for its training labels (src/clap_embedding) and
        EXTRA_EMBED_DIR's for the rest."""
        if not (flexsed_dir / "src" / "models").is_dir():
            raise FileNotFoundError(f"FlexSED model code not found in flexsed_dir: {flexsed_dir}")
        sys.path.insert(0, str(flexsed_dir))
        from src.models.sed_decoder import Decoder, TSED_Wrapper
        from src.models.transformer import Dasheng_Encoder
        from src.utils import load_yaml_with_includes

        params = load_yaml_with_includes(str(flexsed_dir / "src" / "configs" / "model.yml"))
        encoder = Dasheng_Encoder(**params["encoder"]).to(device)
        decoder = Decoder(**params["decoder"]).to(device)
        self.model = TSED_Wrapper(encoder, decoder, params["ft_blocks"], params["frozen_encoder"])
        state = (torch.load(ckpt, map_location="cpu") if ckpt
                 else torch.hub.load_state_dict_from_url(FLEXSED_CKPT_URL, map_location="cpu"))
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.device = device
        self.embed_dirs = [flexsed_dir / "src" / "clap_embedding", EXTRA_EMBED_DIR]
        self.embeds = {}  # prompt -> CLAP text embedding

    def _query(self, prompts):
        for p in prompts:
            if p not in self.embeds:
                path = next((d / f"{p}.pt" for d in self.embed_dirs if (d / f"{p}.pt").is_file()), None)
                if path is None:
                    raise ValueError(f"no CLAP embedding for prompt {p!r}; run precompute_clap.py")
                self.embeds[p] = torch.load(path, map_location="cpu")[0]
        return torch.stack([self.embeds[p] for p in prompts])[None].to(self.device)

    @torch.inference_mode()
    def _window(self, wav16, query):
        x = torch.from_numpy(wav16)[None].to(self.device)
        x = x / (x.abs().max() + 1e-9)  # FlexSED peak-normalises each chunk
        return torch.sigmoid(self.model(self.model.forward_to_spec(x), query))[:, 0].float().cpu().numpy()

    def posteriors(self, wav16, extra=()):
        """Posteriors of PROMPTS and the `extra` prompts over the whole of 16 kHz `wav16`. Audio longer
        than SED_WINDOW_S runs in windows with half-window hops; each frame keeps its max."""
        prompts = PROMPTS + [p for p in dict.fromkeys(extra) if p not in PROMPTS]
        query = self._query(prompts)
        n, win = len(wav16), int(SED_WINDOW_S * 16000)
        starts = list(range(0, max(n - win, 0) + 1, win // 2))
        if starts[-1] + win < n:
            starts.append(n - win)
        merged = None
        for s in starts:
            probs = self._window(wav16[s:s + win], query)
            if merged is None:
                frames_per_s = probs.shape[1] / (min(win, n) / 16000)
                merged = np.zeros((len(prompts), max(1, round(n / 16000 * frames_per_s))), np.float32)
            off = round(s / 16000 * frames_per_s)
            span = min(probs.shape[1], merged.shape[1] - off)
            np.maximum(merged[:, off:off + span], probs[:, :span], out=merged[:, off:off + span])
        return Posteriors(merged, n / 16000 / merged.shape[1], prompts)

    @staticmethod
    def track(posteriors, cls):
        """Frame posteriors of the class's prompt."""
        return posteriors.probs[posteriors.prompts.index(CLASS_PROMPTS[cls])]

    @staticmethod
    def score(posteriors, sound, cls, others=()):
        """Max-pool the posteriors over the sound span (start_s, end_s). Returns the class score, the
        strongest other-VocalSound, `others` (prompts that must be absent), speech and music scores,
        and every prompt's score."""
        f0 = int(sound[0] / posteriors.frame_s)
        f1 = max(f0 + 1, int(np.ceil(sound[1] / posteriors.frame_s)))
        scores = dict(zip(posteriors.prompts, posteriors.probs[:, f0:f1].max(axis=1).tolist()))

        def best(prompts):
            return max((scores[p] for p in prompts), default=0.0)

        return {
            "tag_score": scores[CLASS_PROMPTS[cls]],
            "vocalsound_score": best([p for p in VOCALSOUND_PROMPTS if p not in SHARED_PROMPTS.get(cls, [])]),
            "other_score": best(others),
            "speech_score": best(SPEECH_PROMPTS),
            "music_score": scores["Music"],
            "sed_scores": {p: round(v, 3) for p, v in scores.items()},
        }


def _collapse(word):
    """Normalise elongations ("ahhh" -> "ah", "hmmm" -> "hm") and repeated laughs ("hahaha" -> "ha")."""
    return re.sub(r"(.)\1+", r"\1", re.sub(r"^(ha)+h?$", "ha", word))


# Vocalisations ASR transcribes as "words" that are not lexical speech.
ZH_INTERJECTIONS = set("啊阿哦噢喔嗯呃额唉哎诶欸哈呵嘿呼哇呜嗚唔嘶哼嗷呀哟咳嘻噗哧嗝")
EN_INTERJECTIONS = {_collapse(w) for w in (
    "ah", "aha", "oh", "uh", "um", "hmm", "mm", "huh", "ha", "ugh", "phew", "whew", "whoa", "ow",
    "ouch", "eh", "er", "erm", "aw", "heh", "hah", "shh", "psst", "argh", "gah", "yawn", "sigh",
    "gasp", "sniff", "sob", "burp",
)}
TOKEN_RE = re.compile(r"[㐀-鿿]|[^\W\d_㐀-鿿]+")


def lexical_tokens(text):
    """Tokens of an ASR transcript (CJK characters, words of other scripts) that are not interjections."""
    return [
        t for t in TOKEN_RE.findall(text)
        if t not in ZH_INTERJECTIONS and _collapse(t.lower()) not in EN_INTERJECTIONS
    ]


class SpeechDetector:
    """Transcribes a clip with Qwen3-ASR (qwen-asr package); lexical words in the transcript mean
    speech overlaps it. (Whisper was dropped: it hallucinates subtitle credits such as 谢谢大家 on
    non-speech.)"""

    def __init__(self, device, model_name):
        """`model_name`: Qwen/Qwen3-ASR-1.7B (or -0.6B), a local directory or Hugging Face id."""
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = Qwen3ASRModel.from_pretrained(model_name, dtype=dtype, device_map=device, max_new_tokens=64)

    def __call__(self, wav16, language):
        """Returns (transcript, lexical tokens in it). `language`: e.g. "Chinese", or None to detect."""
        text = self.model.transcribe(audio=(wav16, 16000), language=language)[0].text
        return text, lexical_tokens(text)
