# split-anime-video

**A Claude Code skill that turns a plain talking-head recording into a split-screen Short: one person
stays real, the presenter becomes a consistent anime character with a talking mouth and an anime
voice-over.** It is a guided workflow, not a one-click filter: at every step the skill shows you
something (a contact sheet, a storyboard, a voice sample, a GIF) and waits for your call before it
spends anything.

▶️ **Made with it:** [A total beginner tries Halfchess puzzles (3 games of chess, ever)](https://www.youtube.com/shorts/Qcb1xOBL_rY)
(YouTube Short, 2:11, for the chess app [Halfchess](https://www.halfchess.com/halfchess))

| Real frame vs. final frame | Talking mouth (two sprites, driven by the voice) |
|---|---|
| <img src="assets/before_after.png" width="360"> | <img src="assets/talking_loop.gif" width="420"> |

## What it does

1. **Frames and layout**: pulls a keyframe every 10 s into a numbered contact sheet and asks which
   layout you want: split one recording, two recordings side by side, or one above the other. You
   sort frames into "safe", "hand on face", "show the whole real frame" and "skip".
2. **Transcript and cleanup**: local Whisper transcript; it proposes what to cut, where the
   punchline is, and what to keep verbatim.
3. **Script and captions**: rewrites the presenter's part into a tight monologue that stays
   inside your brand or claims guide, plus a few caption cards.
4. **Who speaks when**: local speaker embeddings (ECAPA) label every 0.25 s as presenter, guest,
   silence or overlap, so the guest's part keeps only clean, single-speaker audio.
5. **Avatar design**: a few anime options from one frame of your face; you pick or mix. One
   reference image is then used for every frame, so the character never drifts.
6. **Heads**: the presenter's head is redrawn per keyframe with a chosen expression. **Only the head
   is kept**; everything below the neck is your real photo.
7. **Mouths and voice**: an open-mouth and a closed-mouth sprite per talking pose, plus an anime
   voice for the rewritten lines, checked word for word.
8. **Storyboard and render**: a timeline you can read and edit (`plan.json`), then a local render:
   locked seam, the guest's side widens while they talk, captions, an "AI animation" tag, an
   optional music bed, 1080x1920.

9. **Polish (optional)**: soft seam instead of the white line, shared colour grade, pop-in captions with
   a hook and call-to-action pills, short zoom-pops on a few punchlines, and for the guest's fumbles:
   cut them, or mute her and show a thought bubble over her head with the app's own music underneath.
   Also: seam cleanup (`seam_check.py`), full-screen moments for either person, and silent insert clips
   such as a board animation (`board_shrink.py`, `overlay_insert.py`).

## Why it is built this way (things learned the hard way)

<img src="assets/hands_fix.png" width="300" align="right">

- **Image models can't be trusted with hands.** Asked to "only change the head", Gemini still added
  a floating open hand or a second arm in most frames (left image). Prompting harder didn't help,
  and a head-only reference made it lose the head's size and position. The fix is deterministic:
  keep the generated head, paste the real body back from the neck down (right image).
- **Consistency beats variety.** Mixed faces were the first thing rejected. One avatar reference,
  expressions varied by prompt.
- **Talking mouths without video models.** A video model (AnimateDiff in a local ComfyUI) was far
  too slow on a 16 GB laptop and drew the wrong character. Two sprites per pose, mouth-only
  compositing, and a voice-envelope switch with hysteresis look like speech for about $0.04 a pose.
- **Audio models ad-lib.** The TTS model sometimes invented sentences, so every line is transcribed
  back with Whisper and regenerated until it matches the script.
- **Verify everything.** An API "success" often meant the unchanged photo came back; the head script
  measures the change and retries.
- **Speaker separation:** pitch tracking and resemblyzer failed on two voices on one phone; ECAPA
  embeddings against a reference clip of each speaker worked.
- **Batch renders** are joined by re-encoding: stream-copy joins dropped a frame per join and the
  lips drifted.
- **A 429 from Gemini was the monthly spend cap**, not a rate limit. The scripts stop instead of
  looping.

## What it costs to make one video

Prices as listed by the providers in November 2026; check current prices before you start.
Gemini 2.5 Flash Image is about **$0.039 per image**.

| Step | What is paid for | Typical count | Cost |
|---|---|---|---|
| Avatar design | Gemini image | 3-4 options | $0.12-0.16 |
| Heads | Gemini image, incl. ~30% retries | 12-18 keyframes | $0.60-0.95 |
| Talking mouths | Gemini image | 8-10 poses | $0.30-0.40 |
| Anime voice | OpenRouter `openai/gpt-audio`, incl. retries | 6-20 short lines | $0.10-0.40 |
| Transcript, speaker labels, compositing, music, render | runs locally | - | $0 |
| **Total** | | **2-3 minute Short** | **about $1.10-1.90** |

Plan on **$2-3** if you experiment with styles. The first run of this project cost more, because it
tried full-body redraws, a local video model and several voices before settling on this pipeline.
Not included: your Claude Code plan or usage, which runs the workflow.

## Install

```bash
git clone https://github.com/naval200/split-anime-video-skill ~/.claude/skills/split-anime-video
cd ~/.claude/skills/split-anime-video
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # then add your keys; .env is git-ignored
```
You also need `ffmpeg`. Speaker labelling needs `torch` and `speechbrain` (in requirements). The voice
check uses `mlx-whisper` on Apple Silicon; swap in another Whisper build elsewhere.

Then in Claude Code: *"Make an anime split-screen version of interview.mp4. I'm the one on the right."*

## Run the scripts yourself

```bash
cd scripts
python keyframes.py --video clean.mp4 --out keys_src --sheet keys_sheet.png
python make_avatar.py --frame keys_src/008.png --ideas "clean anime, close to my face" "funny pompadour"
python gen_heads.py --ref avatars/option_2.png --jobs ../examples/jobs.example.json --out heads
python head_tools.py mouth --base heads/C2.png --out heads/C2_open.png --state open
python speakers.py --media clean.mp4 --presenter 0-40 --guest 300-330 --out labels.json
python tts_verified.py --script ../examples/script.example.json --out voice
python plan_timeline.py --source clean.mp4 --labels labels.json --script script.json --voice voice --intro 1,2 --outro 3 --out plan.json
python render_split.py plan.json --out final.mp4
```
Every script has `--help`. `examples/plan.example.json` shows the full plan format.

## Files

| | |
|---|---|
| `SKILL.md` | the workflow Claude follows, with a review gate at every step |
| `scripts/keyframes.py` | keyframes + numbered contact sheet |
| `scripts/compose_two.py` | two recordings side by side or stacked |
| `scripts/make_avatar.py` | avatar options |
| `scripts/gen_heads.py` | head per keyframe, change check, retries |
| `scripts/head_tools.py` | head-only composite, mouth sprites, contact sheets |
| `scripts/speakers.py` | who speaks when (ECAPA) |
| `scripts/tts_verified.py` | anime voice, Whisper-verified |
| `scripts/plan_timeline.py` | timeline + readable storyboard |
| `scripts/render_split.py` | batch renderer |
| `scripts/music_bed.py` | small synthesized music bed |
| `scripts/seam_check.py` | contact sheet of the strip beside the seam, to spot crossings |
| `scripts/board_shrink.py` | silent 8x8 -> 4x8 board animation for a full-screen insert |
| `scripts/overlay_insert.py` | lay an insert clip over a finished render |

## Responsible use

Only use footage of people who agreed to it, and label the result as AI-generated (the renderer
adds an "AI animation" tag; on YouTube also answer "Yes" to altered or synthetic content). Keys stay
in `.env` or the environment and are never written into project files.

## Licence

MIT. Built by Naval Saini with Claude Code, Gemini 2.5 Flash Image, OpenAI gpt-audio (via
OpenRouter), Whisper, SpeechBrain ECAPA, ffmpeg, NumPy and Pillow.
