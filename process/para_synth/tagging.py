"""LLM transcript tagging: the diagram's "Qwen/Gemini" box + its callout —
"Add one of these tag (para tag exist in NV dataset) to the transcript without alter the
meaning".

New (not in the source notebook — cell 11's own markdown says this step already happened
upstream of the notebook; it only parsed `[tag]` back out of an already-tagged transcript
with a regex). This module is a real implementation of that upstream step, so the repo
covers the whole diagram end-to-end: given a plain transcript, ask an LLM to weave in
*one* paralinguistic tag from the VocalSound vocabulary without changing anything else, then
verify that promise mechanically rather than trusting the model's output blind.

One backend: **Qwen3-Omni served by vLLM behind its OpenAI-compatible API** (see
`scripts/call_omni.py` upstream, which this mirrors). The hosted DashScope and Gemini
backends this module used to carry are gone — the pipeline now runs on the same host as the
model server, so there is no API key anywhere and audio never has to be encoded into the
request: vLLM opens a `file://` URI off its own disk, under whatever
`--allowed-local-media-path` it was started with. That path must cover both the speech
corpus and the VocalSound directory.

Two placement modes:

  - **free** (`tagging.slot_constrained: false`) — the model returns the whole transcript
    with a tag woven in wherever it likes, and `_extract_single_tag()` checks mechanically
    that nothing else changed. The position is unconstrained, so it usually falls
    mid-phonation; see para_synth/slots.py for the measurement.
  - **slot-constrained** (the default) — the model is offered only positions VAD found a
    real pause at, and answers with `{"slot": N, "tag": "..."}`. It never echoes the
    transcript; `slots.insert_tag_at()` writes it. Nothing needs verifying because nothing
    can be altered, and the position is a pause by construction.

Both modes attach the recording whenever they are given one, which is what lets the model
choose a tag that suits the actual delivery rather than what the text alone suggests.

Both modes also take the tag list per call rather than always offering all of VS_CLASSES:
`TagBalancer` keeps a running count across the batch and temporarily retires any tag the
model has been over-choosing, so a run doesn't come out as half sighs.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import requests

from para_synth.dataset import TAG_RE
from para_synth.vocalsound import VS_CLASSES

SYSTEM_PROMPT = """You insert paralinguistic annotations into speech transcripts.

Add exactly ONE tag from this list to the transcript, in square brackets, at the point in \
the sentence where that sound would naturally occur: {tags}

Rules:
- Add one of these tags to the transcript without altering the meaning.
- Do not change, remove, reorder, or paraphrase any existing word.
- Insert the bracketed tag as a standalone token between two existing words (or at a \
sentence boundary) — never inside a word.
- Output ONLY the resulting transcript, nothing else — no explanation, no quotes.
"""

AUDIO_SYSTEM_PROMPT = SYSTEM_PROMPT + """
You are also given the recording this transcript came from. Listen to the delivery — pace,
energy, breathiness, and where the speaker actually pauses — and choose both the tag and its
position to suit that delivery, placing it where the speaker draws breath or pauses rather \
than mid-phrase. The recording does NOT contain the sound you are adding; you are deciding \
which one would plausibly belong there.
"""

SLOT_SYSTEM_PROMPT = """You choose where a paralinguistic sound belongs in a recording.

You are given a recording and its transcript. The transcript has numbered markers — <1>, \
<2>, … — at the points where the speaker actually pauses. These are the only positions \
available to you.

Listen to the delivery, then choose:
  - the ONE marker where a paralinguistic sound would most plausibly occur, and
  - the ONE tag that fits what the speaker is doing there, from this list: {tags}

The recording does NOT already contain the sound; you are deciding which one would belong.

Answer with JSON and nothing else: {{"slot": <marker number>, "tag": "<tag>"}}
If none of the offered positions would plausibly carry any of these sounds, answer \
{{"slot": null}}.
"""

DEFAULT_SERVER_URL = "http://localhost:8000"
# vLLM serves the model under the name it was launched with, which for a local checkout is
# the checkout path rather than a hub id — see scripts/call_omni.py's --model default.
DEFAULT_MODEL = "/path/to/models/Qwen3-Omni-30B-A3B-Instruct"
DEFAULT_TIMEOUT_S = 600


class TaggingError(Exception):
    pass


class NoSuitableSlot(TaggingError):
    """The model was offered pause positions and rejected all of them.

    Distinct from the other tagging failures because it is an answer, not a malfunction:
    retrying will produce the same verdict, and the row should be skipped rather than
    re-asked.
    """


class TagNotOffered(TaggingError):
    """A usable slot, but a tag outside the offered list: unknown, or retired for now."""

    def __init__(self, slot: int, tag: str, offered: list[str]):
        super().__init__(f"tag {tag!r} is not one of the offered tags {offered}")
        self.slot = slot
        self.tag = tag


@dataclass
class TaggingResult:
    text: str
    tag: str
    # Which offered pause was chosen, in slot-constrained mode. None on the free path,
    # where the position came out of the model's own prose and no pause was involved.
    slot_i: int | None = None


class TagBalancer:
    """Running tag counts for a batch, and the tags still open to the model.

    Left alone the model settles on a few favourites — the same sigh for every weary
    sentence — and the rest of the vocabulary barely appears. A tag holding more than
    `max_share` of the tags handed out so far is dropped from the list the model is offered;
    as other tags accumulate its share falls back under the cap and it is offered again, so
    retirement is temporary by construction.

    The share is taken over at least `warmup` tags, so the first few picks of a run (one
    pick is 100% of one) don't retire their tag outright: with `max_share` 0.25 and `warmup`
    20, a tag picked 6 times in the first 20 rows is retired, and 10 sighs in 20 rows is
    well past that.

    `max_share` 1.0 never retires anything. Anything below 1/len(tags) is refused, since it
    could retire every tag at once; at or above it at least one tag always stays open.
    """

    def __init__(self, max_share: float = 1.0, warmup: int = 0, tags: list[str] = VS_CLASSES):
        if max_share * len(tags) < 1:
            raise ValueError(
                f"max_share {max_share} is below 1/{len(tags)} — with {len(tags)} tags that "
                f"could retire all of them at once"
            )
        self.max_share = max_share
        self.warmup = warmup
        self.counts = dict.fromkeys(tags, 0)

    def record(self, tag: str) -> None:
        """Count one tag, bracketed or not. A tag outside the vocabulary (one since removed
        from VS_CLASSES, say) is ignored rather than counted toward anyone's share."""
        tag = tag.strip().strip("[]").lower()
        if tag in self.counts:
            self.counts[tag] += 1

    def forget(self, tag: str) -> None:
        """Un-count one tag: the old tag of a row being re-tagged, which no longer stands."""
        tag = tag.strip().strip("[]").lower()
        if self.counts.get(tag, 0) > 0:
            self.counts[tag] -= 1

    def _cap(self) -> float:
        return self.max_share * max(sum(self.counts.values()), self.warmup)

    def available(self) -> list[str]:
        """The tags to offer the model next, in vocabulary order."""
        cap = self._cap()
        return [t for t, n in self.counts.items() if n <= cap]

    def retired(self) -> list[str]:
        cap = self._cap()
        return [t for t, n in self.counts.items() if n > cap]


def _extract_single_tag(original: str, candidate: str, tags: list[str] = VS_CLASSES) -> str:
    """Verify `candidate` differs from `original` by exactly one inserted `[tag]` token
    (tag drawn from `tags`) and nothing else — defends "without alter the meaning"
    mechanically instead of trusting the model. Raises TaggingError otherwise."""
    tags_found = TAG_RE.findall(candidate)
    if len(tags_found) != 1:
        raise TaggingError(f"expected exactly one [tag], got {tags_found!r} in {candidate!r}")
    tag = tags_found[0].strip().lower()
    if tag not in tags:
        raise TaggingError(f"tag {tag!r} is not one of the offered tags {tags}")

    stripped = TAG_RE.sub(" ", candidate)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    original_norm = re.sub(r"\s+", " ", original).strip()
    if stripped != original_norm:
        raise TaggingError(
            f"tagged transcript changed more than the inserted tag:\n"
            f"  original (normalized): {original_norm!r}\n"
            f"  stripped candidate:    {stripped!r}"
        )
    return f"[{tag}]"


def _audio_uri(audio_path: str | Path) -> str:
    """`file:///...` for a local recording, or an http(s)/data URI passed straight through.

    vLLM requires a URL scheme and reads the file itself, so the path is resolved against
    *this* process's filesystem on the assumption it is the server's too. That assumption is
    the whole reason no upload or base64 encoding happens here.
    """
    audio_path = str(audio_path)
    if audio_path.startswith(("http://", "https://", "data:", "file:")):
        return audio_path
    path = Path(audio_path)
    if not path.exists():
        raise TaggingError(f"audio file not found: {path}")
    return path.resolve().as_uri()


def _build_payload(
    prompt: str,
    text: str,
    *,
    model: str,
    audio_path: str | Path | None = None,
    max_tokens: int = 2560,
) -> dict:
    """The exact JSON body sent to `/v1/chat/completions`.

    Instructions ride as a text part of the *user* message rather than a system message,
    following scripts/call_omni.py — the only configuration known to work against this
    server and this model. The audio part comes first, which is the order the Qwen3-Omni
    chat template documents for audio-then-question prompts.
    """
    content: list[dict] = []
    if audio_path is not None:
        content.append({"type": "audio_url", "audio_url": {"url": _audio_uri(audio_path)}})
    content.append({"type": "text", "text": f"{prompt}\n\n{text}"})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "top_p": 0.95,
    }


def _vllm_request(
    prompt: str,
    text: str,
    *,
    server_url: str,
    model: str,
    audio_path: str | Path | None = None,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> str:
    """One completion from the vLLM-served omni model. Raises TaggingError on any failure.

    Every transport failure is folded into TaggingError so the retry loops below treat a
    dropped connection the same way they already treat a malformed reply — a server that
    was still loading its weights is exactly as retryable as a model that forgot the JSON.
    """
    payload = _build_payload(prompt, text, model=model, audio_path=audio_path)
    url = server_url.rstrip("/") + "/v1/chat/completions"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
    except requests.RequestException as e:
        raise TaggingError(f"vLLM request to {url} failed: {e}") from e
    except ValueError as e:  # json() on a non-JSON body
        raise TaggingError(f"vLLM at {url} returned a non-JSON body: {e}") from e

    try:
        return (body["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError) as e:
        raise TaggingError(f"unexpected reply shape from {url}: {body!r}") from e


def _free_prompt(text: str, audio_path: str | Path | None, tags: list[str]) -> tuple[str, str]:
    """(instructions, body) for free placement — the audio variant when there is audio."""
    base = AUDIO_SYSTEM_PROMPT if audio_path is not None else SYSTEM_PROMPT
    return base.format(tags=", ".join(tags)), text


def _slot_prompt(text: str, slots: list, tags: list[str]) -> tuple[str, str]:
    """(instructions, body) for slot-constrained placement, with the markers rendered in."""
    from para_synth.slots import render_with_markers

    return SLOT_SYSTEM_PROMPT.format(tags=", ".join(tags)), render_with_markers(text, slots)


def preview_request(
    text: str,
    *,
    model: str = DEFAULT_MODEL,
    audio_path: str | Path | None = None,
    slots: list | None = None,
    tags: list[str] = VS_CLASSES,
) -> dict:
    """The payload `choose_slot`/`insert_para_tag` would POST, built but not sent.

    Backs `para-synth tag-transcripts --dry-run`. Everything the real call does up to the
    network is exercised here — the marker rendering, the prompt assembly and the `file://`
    resolution — which is the only way to check the wiring without spending a GPU round
    trip on it.
    """
    if slots is not None:
        prompt, body = _slot_prompt(text, slots, tags)
    else:
        prompt, body = _free_prompt(text, audio_path, tags)
    return _build_payload(prompt, body, model=model, audio_path=audio_path)


def insert_para_tag(
    text: str,
    server_url: str = DEFAULT_SERVER_URL,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
    audio_path: str | Path | None = None,
    timeout: int = DEFAULT_TIMEOUT_S,
    tags: list[str] = VS_CLASSES,
) -> TaggingResult:
    """Ask the model to insert one paralinguistic tag into `text`, retrying on a failed
    mechanical check (wrong tag count, tag outside `tags`, or any other text altered).
    Raises TaggingError if `max_retries` is exhausted.

    `audio_path` is optional: with it the model hears the delivery and can place the tag to
    suit it, without it the decision comes from the text alone.
    """
    prompt, body = _free_prompt(text, audio_path, tags)

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            candidate = _vllm_request(
                prompt, body, server_url=server_url, model=model,
                audio_path=audio_path, timeout=timeout,
            )
            tag = _extract_single_tag(text, candidate, tags)
            return TaggingResult(text=candidate, tag=tag)
        except TaggingError as e:
            last_error = e
            print(f"warning: tagging attempt {attempt + 1}/{max_retries + 1} failed: {e}")
    raise TaggingError(f"gave up after {max_retries + 1} attempts: {last_error}")


_SLOT_IN_TEXT = re.compile(r"slot[^0-9a-z]*(null|none|\d+)", re.I)


def _tag_key(tag: str) -> str:
    """Letters only, lowercased: `"[Throat clearing]"` and `throatclearing` compare equal."""
    return re.sub(r"[^a-z]", "", str(tag).lower())


def _parse_slot_choice(
    raw: str, n_slots: int, tags: list[str] = VS_CLASSES, vocabulary: list[str] = VS_CLASSES,
) -> tuple[int, str]:
    """`{"slot": 3, "tag": "laughter"}` -> (3, "laughter").

    Lenient about form, strict about content. Re-asking costs another call with the audio
    attached, so a reply whose meaning is clear is read even when it is not valid JSON:
    prose or a ```json fence around it, `"<2>"` or `"2"` for the slot, a mangled key
    (`{"slot}: <1>, "rag": "yawn"}`), or a tag in other case, spacing or brackets. When the
    `tag` key is missing, the one vocabulary tag named in the reply is taken.

    What still raises: no readable slot, a slot outside 1..n_slots, no tag or more than one
    candidate, and — as TagNotOffered, so the caller can say why — a tag outside `tags`
    (unknown, or retired for now). `{"slot": null}` raises NoSuitableSlot.
    """
    obj = {}
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m is not None:
        try:
            parsed = json.loads(m.group(0))
            obj = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass

    slot = obj.get("slot", ...)  # Ellipsis: no usable "slot" key
    if slot is None:
        raise NoSuitableSlot("the model rejected every offered pause position")
    if isinstance(slot, bool) or not isinstance(slot, int):
        # "<2>" or "2" as the value, or no readable key at all: find the number in the text.
        found = _SLOT_IN_TEXT.search(raw if slot is ... else f"slot {slot}")
        if found is None:
            raise TaggingError(f"no slot number in the reply: {raw!r}")
        if found.group(1).lower() in ("null", "none"):
            raise NoSuitableSlot("the model rejected every offered pause position")
        slot = int(found.group(1))
    if not 1 <= slot <= n_slots:
        raise TaggingError(f"slot {slot} is not one of 1..{n_slots}")

    by_key = {_tag_key(t): t for t in [*vocabulary, *tags]}
    if obj.get("tag"):
        named = str(obj["tag"])
        tag = by_key.get(_tag_key(named), named.strip().strip("[]\"'").lower())
    else:
        lowered = raw.lower()
        named = [t for t in by_key.values()
                 if re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", lowered)]
        if len(named) != 1:
            raise TaggingError(f"no single tag in the reply ({named or 'none'}): {raw!r}")
        tag = named[0]
    if tag not in tags:
        raise TagNotOffered(slot, tag, tags)
    return slot, tag


def choose_slot(
    text: str,
    slots: list,
    audio_path: str | Path,
    server_url: str = DEFAULT_SERVER_URL,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
    timeout: int = DEFAULT_TIMEOUT_S,
    tags: list[str] = VS_CLASSES,
    vocabulary: list[str] | None = None,
) -> TaggingResult:
    """Ask the model to pick one of `slots` (para_synth.slots.Slot) and one of `tags` for
    it, then build the tagged transcript from that choice.

    Always sends the recording: the whole point of constraining the position to a real pause
    is that the model can hear which pause is a breath worth filling and which is a
    hesitation. Raises NoSuitableSlot when it declines every position, and TaggingError when
    it fails to answer usably within `max_retries`.

    A retry says what was wrong with the previous answer. Re-sending the same prompt at this
    temperature mostly gets the same answer back, so an unknown tag ("swallow") or a retired
    one was failing all three attempts and dropping the row. `vocabulary` is the full tag
    set `tags` was narrowed from: if the model still insists on a tag from it that is
    retired for now, the row keeps that tag rather than being lost — the balancer counts it,
    so the tag stays retired longer. A tag outside the vocabulary is never accepted.
    """
    from para_synth.slots import insert_tag_at

    if not slots:
        raise NoSuitableSlot("no pause positions were offered")
    prompt, body = _slot_prompt(text, slots, tags)
    vocabulary = vocabulary or tags

    note = ""
    insisted: TagNotOffered | None = None
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = _vllm_request(
                prompt + note, body, server_url=server_url, model=model,
                audio_path=audio_path, timeout=timeout,
            )
            slot_i, tag = _parse_slot_choice(raw, len(slots), tags, vocabulary)
            slot = slots[slot_i - 1]
            return TaggingResult(text=insert_tag_at(text, slot, tag), tag=f"[{tag}]", slot_i=slot_i)
        except NoSuitableSlot:
            raise
        except TagNotOffered as e:
            last_error = e
            insisted = e if e.tag in vocabulary else None
            note = (f"\n\nYour previous answer used the tag \"{e.tag}\", which is not available. "
                    f"Use exactly one tag from this list: {', '.join(tags)}.")
            print(f"warning: slot choice attempt {attempt + 1}/{max_retries + 1}: {e}")
        except TaggingError as e:
            last_error = e
            note = ('\n\nYour previous answer could not be read. Reply with only this JSON, '
                    'nothing else: {"slot": <marker number>, "tag": "<tag>"}')
            print(f"warning: slot choice attempt {attempt + 1}/{max_retries + 1} failed: {e}")
    if insisted is not None:
        slot = slots[insisted.slot - 1]
        print(f"   kept {insisted.tag!r} (retired for now) after {max_retries + 1} attempts "
              f"rather than drop the row")
        return TaggingResult(text=insert_tag_at(text, slot, insisted.tag), tag=f"[{insisted.tag}]",
                             slot_i=insisted.slot)
    raise TaggingError(f"gave up after {max_retries + 1} attempts: {last_error}")
