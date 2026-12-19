# How the dataset is built

This document describes the method behind the para-synth dataset: what each row is, where
its parts come from, and the decisions made at every step, with the measurements behind
them. It is written for someone who wants to understand, cite or reproduce the data, not
run the code. For running it, see `README.md`. For the engineering detail behind each step,
see `docs/PIPELINE.md`.

## 1. What a row is

Each row is a real Vietnamese speech recording with **one non-verbal vocal event** spliced
into it, plus the recording's transcript with a matching inline tag at the same point:

```
… tức là như vậy mình [laughter] phải hỏi là , khi , mà , …
```

The event is a laugh, sigh, cough, throat-clear, sneeze or sniff. It is taken from a
recording of a different person and re-voiced into the host speaker's voice before it is
inserted. Everything outside the two splice junctions is the speaker's original audio,
sample for sample.

The intended use is training paralinguistic-aware TTS ("Para-TTS"): a model that reads
`[laughter]` in its input text and produces a laugh in the target voice at that point.

Three properties shape every decision below:

1. **The tag and the audio agree.** The tag's position in the text and the event's
   position in the audio come from one decision, not two estimates that have to match.
2. **The event sounds like the speaker.** Voice conversion handles identity; clip selection
   handles what conversion leaves alone, such as loudness, recording channel and rhythm.
3. **The edit is hard to hear.** The event goes into a pause the speaker actually left,
   sits at a level and with silence around it that suit that speaker, and every row is
   scored for audible damage before it is kept.

## 2. Source data

### 2.1 Speech

The host recordings are Vietnamese speech with a plain (untagged) transcript per
utterance. The production corpus is ViVoice, read from a JSONL manifest. The pilot batch
in section 6 is 20 utterances of Vietnamese podcast speech, each 15–20 s of mostly
continuous talk.

The pipeline also accepts audio without transcripts; these are transcribed with
Qwen3-ASR-0.6B first. A corpus whose transcripts already carry a tag can enter at step 4.4;
see section 8 for what that path loses.

### 2.2 Non-verbal events: VocalSound

Events come from VocalSound (Gong, Yu and Glass, ICASSP 2022): 21,024 crowdsourced
recordings from 3,365 speakers in six classes, namely laughter, sigh, cough,
throat-clearing, sneeze and sniff. We use the 16 kHz release from its Zenodo mirror
(20,985 clips). After removing clips that are too quiet (peak below 0.05 of full scale) or
too short (under 0.35 s once silence is trimmed), 20,648 remain, about 3,440 per class.

For the production dataset the clip pool is limited to VocalSound's **test and validation
splits** (5,446 clips, about 907 per class). Those two splits share no speakers (574 and
300). This keeps the synthetic data clear of the training split, so a vocal-sound
classifier trained on VocalSound can still be evaluated fairly on our output. The pilot
batch drew from the full corpus.

The tag vocabulary is exactly these six class names, so a tag maps to one class with no
ambiguity.

## 3. Overview

![Synthesis diagram](synthesis.drawio.png)

For each utterance:

| step | question | method |
|---|---|---|
| 4.1 | Where could an event go? | Pauses found by voice activity detection (VAD) that fall between two force-aligned words |
| 4.2 | Which position, and which event? | An audio LLM listens to the recording and picks one candidate position and one tag |
| 4.3 | Which recording of that event? | Weighted random choice of a VocalSound clip, favouring clips that match this speaker's level, channel and rhythm |
| 4.4 | How does it become this speaker's? | Seed-VC voice conversion, using the utterance itself as the voice reference |
| 4.5 | How is it inserted? | Fades at both junctions, plus a silence sized to the speaker's own pauses and filled with the recording's own background noise |
| 4.6 | Is it good enough to keep? | No-reference quality scoring (NISQA), compared against the source recording |

An utterance yields at most one row. It is dropped, not repaired, if it has no usable
pause, if the LLM declines every position, or if the finished audio fails the quality
check.

## 4. Method

### 4.1 Candidate positions: pauses between words

The tag's position in the text and the cut point in the audio have to describe the same
place. A first version of the pipeline let an LLM place the tag anywhere in the text, then
used forced alignment to find the matching time. That fails on connected speech: the
boundary between two words is usually continuous voicing, not silence. On the pilot batch
the cut landed on speech nearly as loud as the surrounding audio (median boundary activity
0.85; see 4.6). Moving the cut to the nearest pause did not help either: the nearest pause
was a median 2.02 s away, far enough that the event would sit between different words than
the transcript says. Within a 0.5 s limit, 19 of 20 rows had no pause in reach.

So the order is reversed, as in SynParaSpeech (arXiv:2509.14946): find the pauses first,
then let the model choose among them.

1. **Pause detection.** Silero VAD finds speech regions. Regions less than 0.10 s apart are
   merged, so closures before stop consonants and glottal breaks do not count as pauses.
   The gaps between the remaining regions are trimmed by 0.05 s at each edge, where the
   next word's energy is already rising. Gaps shorter than 0.12 s after trimming are
   dropped, as are silences before the first word and after the last.
2. **Word timing.** Qwen3-ForcedAligner-0.6B aligns the untagged transcript to the audio
   and returns a start and end time for each word. It needs no pronunciation dictionary.
   That matters for Vietnamese conversational fillers (à, ha, thì …), which dictionary-based
   aligners treat as unknown words and give unreliable timings.
3. **Matching pauses to text.** A pause becomes a candidate *slot* if it overlaps the gap
   between two aligned words. Each slot records its midpoint time, its width, and the
   character offset in the transcript of the word that follows it. If two pauses fall in
   the same word gap, only the longer one is kept.

Mapping aligner words back to transcript characters fails closed. The aligner drops tokens
that are pure punctuation, and these transcripts contain standalone commas. If any real
word cannot be matched in order, the utterance gets no slots and is skipped, rather than
risking a tag between the wrong two words.

On the pilot batch, 16 of 20 utterances had at least one slot: 47 slots in total, a median
of 2 per utterance, with pauses from 0.20 to 1.20 s long. The other 4 had no qualifying
pause and were dropped. That costs about 20% of the yield on near-continuous podcast
speech, but guarantees that every delivered event sits in a real pause.

### 4.2 Choosing the position and the tag

Qwen3-Omni-30B-A3B-Instruct, served locally with vLLM, receives the recording itself and
the transcript with numbered markers at the slots:

```
… chiến lược , <1> tức là như vậy mình <2> phải hỏi là …
```

The instruction (`SLOT_SYSTEM_PROMPT` in `para_synth/tagging.py`) asks the model to listen
to the delivery and pick the one marker where a non-verbal sound would most plausibly
occur, and the one tag that fits what the speaker is doing there. It is told that the
recording does not already contain the sound. The answer must be JSON,
`{"slot": N, "tag": "<class>"}`, or `{"slot": null}` if no position suits any of the six
sounds. Sampling uses temperature 0.2 and top-p 0.95.

The reply is validated: the slot must be one of those offered and the tag must be one of
the six classes. An invalid reply is retried, up to three attempts in all. A `null` answer
is treated as a decision, not an error, and the utterance is skipped.

The model never writes transcript text. The tagged transcript is built in code by
inserting `[tag]` at the chosen slot's character offset, so the original words are kept
exactly. The splice time is the chosen slot's midpoint, so text and audio refer to the
same point by construction.

Audio matters here because a numbered position means little from text alone. Listening is
what lets the model tell a breath pause from a hesitation, and judge whether a laugh or a
sigh fits the speaker's mood at that moment.

### 4.3 Choosing the event clip

The tag fixes the VocalSound class. Within the class, one clip is drawn at random,
weighted towards clips that suit this speaker at this moment.

**What to match on.** Seed-VC rebuilds some properties of a clip from the target speaker
and passes others through from the source. Matching on a property the conversion rebuilds
is wasted effort, so each property was measured on converted output before it was used:

| property | survives conversion? | evidence | used? |
|---|---|---|---|
| speaker identity / timbre | no | rebuilt from the target's CAM++ speaker embedding | no |
| pitch level | no | regressing converted F0 on source and speaker F0 gives a source coefficient of +0.04 against 0.84 for the speaker | no |
| pitch contour | no | source vs. converted F0 contour correlation +0.14 | no |
| channel (noise, SNR) | yes | source hiss is reproduced; clip SNR spans 33–60 dB (p10–p90) against 42–55 dB for the speech | yes |
| intensity | yes | crest factor changes by a median 0.06 octave through conversion | yes |
| tempo | yes | envelope rate changes by a median 0.147 octave | laughter only |
| loudness trend (tilt) | yes | conversion changes timbre, not the shape of the amplitude envelope | yes, at half weight |

These measurements hold with Seed-VC's F0 conditioning off, which is how the dataset is
built. Turning it on would make pitch pass through, and the table would need re-measuring.

**Measures.** Each clip is measured after trimming silence. The speaker is measured on the
2.5 s of speech just before the cut.

- *Intensity.* For a clip, the mean of its crest-factor rank and duration rank within its
  class (rank 0..1). For the speaker, the rank of the context window's RMS among all
  windows of the same length in the utterance, meaning "how loud is this moment for this
  speaker". Both are ranks because absolute levels mostly reflect microphone gain.
- *Clarity.* SNR as the 90th over the 10th percentile of 20 ms frame RMS, in dB, clamped
  to 0–60 dB. The speaker's SNR is measured over the whole recording, since the channel
  does not change within a take.
- *Tempo.* Envelope peaks per second.
- *Tilt.* Slope of a straight line fitted to the log envelope, in dB from start to end.
  Negative means trailing off.

**Sampling.** Each axis distance is divided by a tolerance, chosen so that 1.0 is a clearly
audible mismatch and set to about a third of the measured spread:

| axis | distance | tolerance | weight λ |
|---|---|---|---|
| intensity | \|clip rank − target rank\| | 0.35 | 1.0 |
| clarity | \|clip SNR − speaker SNR\| | 12 dB | 1.5 |
| tempo (laughter only) | \|log₂(clip rate / speaker rate)\| | 1 octave | 1.0 |
| tilt | \|clip tilt − speaker tilt\| | 18 dB | 0.5 |

Every clip of the class gets the sampling weight `w = exp(−Σ λₐ · dₐ)`, and one clip is
drawn in proportion to `w`.

- **A preference, not a filter.** Every usable clip keeps a nonzero chance, so a soft
  speaker still sometimes gets a big laugh. Real people do that, and the variety helps a
  TTS model.
- **The intensity target is jittered.** It is drawn per row from a normal distribution
  around the speaker's own rank (sd 0.2, clipped to 0..1). A fixed target would assume a
  person's laugh always scales with how loudly they were talking.
- **Clarity weighs most.** VocalSound's crowdsourced microphones vary far more than its
  speakers' loudness, and a noisy clip in a clean recording is the most audible mismatch.
- **Tempo applies to laughter only.** Coughs, sneezes, throat-clears and sniffs are
  reflexes, and their timing has nothing to do with speaking rate.
- **Tilt has half weight.** Its scale is measured, but its premise, that a speaker trailing
  off should be followed by a decaying event, has not yet been confirmed by listening.
- **Clipped clips are excluded.** Any clip with more than 1% of samples at full scale is
  removed. This is the only hard gate.

Clip measurements are computed once for the whole pool, so every row samples from the
whole class rather than a random subset. On the pilot batch, against uniform sampling,
this lowered the mean mismatch of the chosen clip by 38% on clarity, 35% on tempo and 5% on
intensity. Intensity had the least room to improve.

### 4.4 Voice conversion

The chosen clip is trimmed of silence, peak-normalised to 0.95, and zero-padded to at least
1 s, which Seed-VC's input chunking requires. It is then converted with Seed-VC v1:

| setting | value |
|---|---|
| source | the VocalSound clip |
| voice reference | the host utterance itself, or the manifest's `ref_audio` if it names a different take |
| diffusion steps | 50 |
| classifier-free guidance rate | 0.7 |
| length adjust | 1.0 (the event's original timing is kept) |
| F0 conditioning | off |
| sample rate | 22,050 Hz (everything is resampled to this) |

F0 conditioning is off because its pitch tracker (RMVPE) is built for speech and singing
and fails on coughs, sniffs and throat-clearing. Seed-VC returns the padding added above,
so the converted event is trimmed again before splicing. Otherwise the junction fades would
land on padding instead of on the event.

Each conversion is scored for speaker similarity with CAM++, the same speaker encoder
Seed-VC uses for its voice reference. We compare the utterance against the converted event
(`sim_converted`) and against the unconverted clip (`sim_raw_baseline`). On the pilot batch
the medians were 0.41 against 0.07, and every conversion scored above its baseline. The
score is kept as a diagnostic and does not filter rows. A one-to-three-second non-speech
sound gives a weaker embedding than an utterance, so a low score means "listen to this
row", not "reject it". An earlier WavLM-based scorer was dropped: on several rows it scored
the unconverted clip as closer to the speaker than the converted one.

### 4.5 Splicing

The recording is cut at the slot's midpoint, and the event is inserted as
`speech[:cut] + gap₁ + event + gap₂ + speech[cut:]`.

**Level.** The event's RMS is set to the RMS of the 2.5 s of speech before the cut, plus a
per-class offset: laughter +3 dB, sneeze +4, cough +2, throat-clear −2, sigh −4, sniff −5.
A laugh is louder than conversation and a sniff is quieter, so one shared target would be
wrong for both. Using the local RMS instead of the utterance's peak means a single loud
consonant elsewhere cannot set the level: in a test, one stray full-scale sample moved a
peak-referenced event by 10.4 dB and a context-referenced one by 0 dB. The event's peak is
capped at 1.5× the speech's 99.9th-percentile level, to catch runaway gain.

**Fades.** A 50 ms exponential fade (curvature k = 5) is applied at all four edges: the end
of the speech before the cut, both ends of the event, and the start of the speech after
it. An exponential fade is used instead of a cosine because it reaches 50% within the first
14% of the fade. That keeps the sharp onset of a laugh, cough or sneeze, which a symmetric
fade audibly softens.

**Silence around the event.** Each side should have about as much silence as this speaker
normally pauses for:

```
base     = median gap between voiced stretches in this utterance, clamped to [0.04, 0.40] s
target   = base × (pre_scale | post_scale)            per event class
inserted = max(0, target − silence already present on that side of the cut)
```

The scales differ before and after the event because breathing does: a laugh ends with
empty lungs and needs a beat and an inhale before speech resumes, while a sniff ends ready
to speak.

| class | pre | post |
|---|---|---|
| laughter | 0.6 | 1.4 |
| sigh | 0.5 | 1.2 |
| cough | 0.7 | 1.0 |
| throat-clear | 0.7 | 1.0 |
| sneeze | 0.8 | 1.3 |
| sniff | 0.5 | 0.7 |

The target is a total, not an addition. Because the cut sits in the middle of a measured
pause, each side already has 0.30–0.53 s of silence on the pilot, which usually meets the
target. Silence was added before the event on 1 of 16 rows and after it on 7, mostly for
the classes with a post scale above 1. Existing silence is never shortened. Any added
silence is filled with the recording's own background: its quietest 100 ms is tiled with
crossfaded seams. Generated white noise was tried first and audibly hissed, because real
noise floors carry little high-frequency energy (1.5% of the energy above 2 kHz in a test
recording, against 82% for the generated noise).

Finally the whole recording is peak-normalised to 0.95 and written as 16-bit PCM at
22,050 Hz.

On the pilot batch, the largest sample-to-sample jump across the cut fell from a mean of
0.00163 with a plain concatenation to 0.00012 with this method, smaller on 15 of 16 rows.
On 10 rows it was below one 16-bit step, so no jump exists in the written file.

### 4.6 Quality filtering

Every finished row is scored. It is kept only if it passes all of these checks:

| criterion | threshold | what it catches |
|---|---|---|
| NISQA MOS drop (source − finished) | ≤ 0.5 | overall quality damage |
| NISQA discontinuity drop (source − finished) | ≤ 0.22 | an audible seam at the splice |
| boundary activity at the cut | ≤ 1.2 | the event interrupting speech instead of a pause |

NISQA v2.0 predicts the mean opinion score (MOS) a listening panel would give, without
needing a clean reference recording. It also reports noisiness, discontinuity, coloration
and loudness, all on a 1–5 scale. The source recording and the finished one are both
scored, and the thresholds apply to the **drop** between them rather than to absolute
scores. An absolute floor mostly measures how clean the input corpus was. The drop measures
what this pipeline did to the recording, and stays meaningful on a corpus that is uniformly
clean or uniformly noisy. Loudness is not thresholded, because the output is
peak-normalised.

Boundary activity covers what NISQA cannot hear. By the time the file is finished, the
fades and the silence have smoothed the junctions, so an event that cuts the speaker off
mid-vowel still sounds like clean audio. This check measures the *source* recording at the
cut: the RMS of the 50 ms on each side divided by the RMS of that whole side. 0 means the
cut is in silence; about 1 means it is in speech as loud as average. A row is judged by its
worse side.

The thresholds were set on the 20-row pilot. The MOS threshold removes one clear outlier,
and any value from 0.40 to 0.55 filters the same rows. The discontinuity and boundary
thresholds were chosen by listening. Rejected rows are kept on disk with their scores; only
the passing rows are exported.

## 5. Output

The deliverable is a JSONL manifest in the same format as the input, so it can replace the
source corpus in any loader that reads it:

```json
{"audio_filepath": "para_2SmY13WuIys_00045.wav", "text": "… khi mà mình [laughter] không trả lời được câu chuyện …", "duration": 19.6333}
```

- `audio_filepath` is relative to the manifest's own folder.
- `duration` is measured again, since the inserted event lengthens the recording.
- Any other column from the input row is copied through unchanged; ViVoice rows, for
  example, keep their `language` field. `ref_audio` is the exception: it is consumed as the
  voice reference in 4.4 and not written out.
- The tag is one of `[laughter]`, `[sigh]`, `[cough]`, `[throatclearing]`, `[sneeze]`,
  `[sniff]`.

Alongside it, `metadata_synth.jsonl` keeps a full record of every row, including rejected
ones: the source recording, the VocalSound clip, the class, the splice time, both
speaker-similarity scores, every selection measure with its target and distance, the
boundary activity, and all NISQA scores for source and result.

## 6. Pilot run

Run with the shipped settings on 20 utterances of Vietnamese podcast speech:

| stage | rows |
|---|---|
| input | 20 |
| at least one pause slot | 16 (47 slots; median 2 per row; pauses 0.20–1.20 s) |
| tagged by the LLM | 16 (laughter 9, sigh 7) |
| synthesised | 16 |
| **passed the quality filter** | **13** (laughter 8, sigh 5) |

Measurements on the 16 synthesised rows:

| measure | value |
|---|---|
| boundary activity, worse side | 0.002–0.056, median 0.006 (free placement: 0.04–1.76, median 0.85) |
| NISQA MOS, source → finished | 4.17–4.92 → 3.48–4.82 |
| MOS drop | −0.09 to +0.75, median +0.12 |
| discontinuity drop | −0.28 to +0.45, median +0.05 |
| CAM++ similarity, converted vs. raw clip | median 0.41 (0.30–0.64) vs. 0.07 |

All three rejections came from NISQA: two on discontinuity and one on MOS. The boundary
check rejected nothing. Placing events only in measured pauses (4.1) removes the problem it
was built to catch, and the check now matters only for input that arrives already tagged.

A few finished rows score higher MOS than their source. This is plausible: the inserted
event is clean converted audio, which dilutes the source's own worst passages.

Synthesis takes about 30 s per row on an RTX 5070 Ti, almost all of it Seed-VC's 50
diffusion steps.

## 7. Reproducibility

- **Seeded.** With `seed: 0`, each row's random generator is derived from its id. Clip
  choice, the jittered intensity target and the room-tone start offset are therefore
  identical across runs and independent of row order or batch size.
- **Deterministic without a seed.** VAD, forced alignment, every acoustic measurement and
  the boundary check involve no randomness.
- **Not seeded: the LLM.** Its sampling temperature is 0.2, so a fresh tagging run may choose
  differently. Each row's chosen slot and tag are saved in `data/work/stages/tagged.jsonl`
  and reused on later runs.
- **Not seeded: Seed-VC's diffusion.** A re-render is a genuinely different take. On a
  repeat of the pre-slot pilot, every splice time and clip choice reproduced exactly, but
  discontinuity drops moved by up to 0.25, changing the kept count from 10 to 13 of 20. A
  NISQA rejection therefore means "this take was bad", not "this row is bad", and
  re-rendering a rejected row may produce a passing take.

Every stage saves its results per row, so one setting can be changed and re-run without
repeating the stages before it. The environment pins `transformers==4.57.6`, which is
required by Qwen3-ForcedAligner; see `README.md` for the install order.

## 8. Limitations

- **One event per utterance, and only in an existing pause of at least 0.12 s.** Events
  that overlap speech, such as laughing while talking or speech breaking into a laugh, are
  not represented. Utterances with no such pause are dropped, about 20% of the pilot.
- **The LLM's class choices are skewed.** On the pilot it chose only laughter and sigh,
  never cough, throat-clear, sneeze or sniff. Unless that is corrected, for example by
  rebalancing per class or constraining the tag, the dataset will under-represent four of
  the six classes. Check the class distribution of every production batch.
- **Events are borrowed, not the speaker's own.** Conversion supplies the speaker's voice,
  but the event's intensity, rhythm and style come from a VocalSound contributor. Those
  contributors were crowdsourced worldwide and few are likely to be Vietnamese speakers.
  Whether that is audible as a cultural mismatch has not been tested.
- **Small calibration set.** Every threshold and tolerance was set on one 20-row batch,
  and two of the three filter thresholds by ear. The per-class silence scales and level
  offsets (4.5) are physically motivated starting values, not measurements, and the tilt
  premise (4.3) has not been confirmed by listening. Re-check all of these on a new corpus.
- **Automatic quality scores only.** No listening test has been run on the output. NISQA
  predicts listener ratings, but it is not a substitute for listeners, and its own
  run-to-run variation (section 7) is comparable to the discontinuity threshold.
- **Already-tagged input is weaker.** When a corpus arrives with tags inline, the position
  was chosen without regard to pauses. The pipeline then finds the time by forced alignment
  and moves the cut at most 0.5 s to reach a pause, which on the pilot succeeded for 1 row
  in 20. Such rows rely on the boundary check in 4.6 instead. A tag that maps to none of the
  six classes is assigned a random class, so its text and audio can disagree.

## 9. Licences

- **VocalSound** is CC BY-SA 4.0. Each finished recording contains a converted VocalSound
  clip, so check what the ShareAlike terms require of the released dataset.
- **NISQA's model weights** are CC BY-NC-SA 4.0 (non-commercial). They are used only to
  score and filter rows, and nothing from them is included in the dataset.
- **The source speech corpus's own licence** applies to the host recordings.
- **Seed-VC, Qwen3-Omni, Qwen3-ForcedAligner and Silero VAD** each carry their own licence.
  Check them before any commercial use of the pipeline.

## References

- Y. Gong, J. Yu, J. Glass. *VocalSound: A Dataset for Improving Human Vocal Sounds
  Recognition.* ICASSP 2022. arXiv:2205.03433.
- *SynParaSpeech.* arXiv:2509.14946. Source of the order "find pauses first, then let an
  LLM choose among them" used in 4.1–4.2.
- Seed-VC: https://github.com/Plachtaa/seed-vc
- G. Mittag et al. *NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech
  Quality Prediction with Crowdsourced Datasets.* Interspeech 2021.
- Qwen3-Omni, Qwen3-ASR and Qwen3-ForcedAligner (Qwen team, Alibaba).
- Silero VAD: https://github.com/snakers4/silero-vad
