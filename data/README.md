# VC7: text release

This folder holds everything needed to rebuild VC7 except the audio. Each row is a real viVoice recording
with one recorded non-verbal sound inserted into a natural pause.

| File | Rows | What it holds |
|---|---|---|
| `vivoice_rows.jsonl` | 29,863 | The source viVoice row of every VC7 row: `id`, `text` (original transcript), `duration` (seconds), `tagged_text` (the transcript with the one inserted tag, as the pipeline wrote it). |
| `vc7_recipe.jsonl` | 29,863 | How each row was made (fields below). |

The audio is not included. Download it from viVoice under viVoice's own terms.

## `vc7_recipe.jsonl` fields

| Field | Meaning |
|---|---|
| `id` | Row id, `<folder>__<stem>` of the viVoice recording. |
| `split` | `train` (29,463) or `dev` (400). |
| `class` | The inserted sound: breathing, laughter, sigh, cough, throatclearing, sneeze or sniff. |
| `text_vc7` | Tagged transcript of the VC7 row. It can also carry tags for sounds the host already made (mostly breaths). |
| `text_vc7raw` | Tagged transcript of the VC7-raw row. It differs from `text_vc7` in 57 rows. |
| `vs_clip` | File name of the inserted clip. VC7 and VC7-raw use the same clip. |
| `clip_source` | Where the clip comes from: `vocalsound` (25,481 rows), `fsd50k` (3,563) or `nvs38k` (819). |
| `splice_at_s` | Where the sound was inserted in the source recording, in seconds. |
| `source_duration_s` | Length of the source recording. |
| `vc7_duration_s`, `vc7raw_duration_s` | Length of the finished rows: 75.47 h for VC7 and 76.22 h for VC7-raw. |

## Rebuilding

1. **Download the source recordings.** Only these rows are fetched, not the whole corpus:

   ```
   python process/scripts/fetch_vivoice_rows.py --export data/vivoice_rows.jsonl \
       --hf capleaf/viVoice --out vivoice_para
   ```

   `capleaf/viVoice` is gated on Hugging Face. Set `HF_TOKEN` to a token from an account that has been
   granted access. The script matches each row by transcript and length, writes the audio under
   `vivoice_para/audio/`, and writes `match_report.jsonl`, which lists the rows it could not match.

2. **Get the clips.**
   - VocalSound: run `process/scripts/download_vocalsound.sh`.
   - FSD50K and NonVerbalSpeech-38K breathing clips: run the extraction in `crawl/` (see
     `crawl/README.md`). The clip names in `vs_clip` match the names it writes.

3. **Render the rows.** Run the pipeline in `process/` with a VC7 config
   (`process/configs/vivoice_para_vs.yaml`, or `vivoice_para_breath.yaml` for breathing; the `_raw`
   configs give VC7-raw). Point it at the files step 1 wrote, and fix the clip and the insertion point
   to the ones used here:
   - `paths.manifest`: `vivoice_para/manifest.jsonl`;
   - `paths.tagged_transcript_dir`: `vivoice_para/tagged/`;
   - `selection.pin_clips`: `data/vc7_recipe.jsonl` (it reads `id` and `vs_clip`);
   - the insertion point: write the align stage file before running, so the stage skips those rows:

     ```
     python -c "import json; [print(json.dumps({'id': r['id'], 'insert_at_s': r['splice_at_s'], 'insert_stage': 'vad_slot'})) for r in map(json.loads, open('data/vc7_recipe.jsonl', encoding='utf-8'))]" > <paths.stage_dir>/align.jsonl
     ```

   Then run the synthesis stage. You don't need the tagging model, because the tags come from
   `tagged/`. Seed-VC is not bit-exact across machines, so the converted sound can differ slightly
   from ours. The final transcripts, including tags for sounds the host already made, are `text_vc7`
   and `text_vc7raw`; the train/dev split is `split`.

## Licences

- The transcripts come from viVoice; use them under viVoice's terms.
- The clips keep their own licences:
  - VocalSound: CC BY-SA 4.0;
  - FSD50K: one licence per clip;
  - NonVerbalSpeech-38K: CC BY-NC 4.0.
- Because of the NonVerbalSpeech-38K clips, VC7 as a whole is for non-commercial use only.
