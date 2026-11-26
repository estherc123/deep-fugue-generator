# Handoff: fugue generator, overall structure, current flaws, next goal (2026-11-26)

**Your goal:** find improvements to the *architecture*: how form, harmony and
voice-leading are planned and how the note model is conditioned, trained and
decoded. The rule-by-rule patching of the last weeks (sections 4–5) has fixed
the audible errors. What remains, "no soul", "no direction", "moving
mindlessly", is unlikely to yield to more sampler rules. Propose, prototype
and A/B architectural changes, and judge them by the owner's ear.

Older, longer history: `HANDOFF.md` (sections 0–0b and later) and
`progress/generator.md` (every table since v1). Branch: `corrupted-bach-pairs`.
Last commit when this was written: `437d34b`.

---

## 1. The owner and the standing rules

- **The owner's ear is the final judge.** Avoid global metric-chasing. Every
  change becomes a 40-fugue set on the listening page and is A/B'd by ear.
  Metrics only diagnose.
- **The owner writes in screenshots and bar numbers.** They point at a passage
  ("set · piece_sN · vK · bar B beat X"). Read it note by note with the
  scratch-style dump (section 7). Several of the biggest bugs were found this way.
- Forbidden-rule breaks must stay **≤ 0.2 per fugue** (`compose_set` log, "forbidden").
- **Nothing destructive** on this PC; post nothing online; never delete
  composition sets (`data/` is git-ignored). Don't run headless Firefox.
- **GPUs:** two RTX 5090s, capped at ~90% (540 W).
- **Commits:** authored by the owner, with **no Claude co-author trailer**:
  `git -c user.name=yuchencai -c user.email=yuchencai286@gmail.com commit -m "..."`
- Run Python as `PYTHONPATH=src .venv/bin/python`.
- **Don't edit code that a running composition batch imports.** Each fugue in
  a batch starts a new process that loads the source.
- **The owner's rules from listening**, also in memory:
  - no hidden fifths in any voice pair;
  - a leap onto a dissonance must be followed by a step, without exception;
  - entries start in consonance;
  - no altered note against its natural form;
  - few octaves on the beat;
  - one or two active voices at a time, the others sustain.

---

## 2. Current best and how to make it

**v7t** = `data/review/compositions_v7t`, at the top of the listening page.

```bash
# one fugue from a held-out Bach subject
PYTHONPATH=src .venv/bin/python -m fugue_data.generator.compose2 \
  --subject-from bach_wtc1_fugue_02 --seed 1 --samples 2 --out data/review/scratch \
  --motives --paced --diss-rules --spin 1.5 --line-weight 0.5 --vl12 --complement 2.0 --sustain 3.0
# the standard 40-fugue test set (10 held-out subjects x seeds 1,2 x 2 samples, ~40 min, both GPUs)
bash tools/metrics/compose_set.sh data/review/compositions_vX --motives --paced --diss-rules \
  --spin 1.5 --line-weight 0.5 --vl12 --complement 2.0 --sustain 3.0 > data/review/compositions_vX.log 2>&1
```

Note model: `data/models/generator_v7_dpo_b.pt`, the compose2 default
(config `config/generator_v7.yaml`, plus the DPO step in `dpo.py`).

**Listening page:** http://127.0.0.1:8777/generator.html. It's served from
`data/review/corruption_site/`; the server process is already running, so
don't kill it. Rebuild it with:

```bash
PYTHONPATH=src .venv/bin/python -m fugue_data.generator.samples_site \
  "composed v7t (…label…)=data/review/compositions_v7t" "composed v7cs (…)=data/review/compositions_v7cs" …
```

Labels must not contain "/": it ends up in an audio file path and breaks.
List every set you want to keep, because the page is rebuilt from scratch.

**Rating page (preference data for RL):**
- Page: http://127.0.0.1:8791/. Start the server with
  `nohup .venv/bin/python tools/rating_server.py &` (`tools/rating_server.py`,
  `tools/rating_page.html`). Ports 8777–8780 belong to older servers; leave them.
- Pairs come from `src/fugue_data/generator/rate_pairs.py`: one opening and
  two 4-bar continuations, the same format `dpo.py` trains on.
- They live in `data/review/rating/pairs/*.npz` and `data/review/rating/site/`:
  the current listing has 40 pairs from v7cr; the v7f pairs are in
  `pairs_v7f.json`.
- Ratings go to `data/review/rating/ratings.jsonl`. There are **10 so far**,
  all on v7f pairs. A DPO loader for these npz pairs is not written yet; the
  plan has to be rebuilt from the pair's meta.

---

## 3. Overall structure (the v7 path)

```
subject ─► PLANNER (rules + seed) ─► per-16th plan arrays ─► NOTE MODEL (transformer) ─► SAMPLER (rules, 8 particles/bar) ─► audit/repair ─► wav
           form_planner.py            "p" dict                  model.py / train.py          sample.py, rules_select.py         compose2.py
```

### 3.1 Planner: `src/fugue_data/generator/form_planner.py`

It's hand-written and open-loop: the whole plan is decided before any free
note exists. `plan_piece(subject, meter, mode, tonic, nv, seed, motives, paced, sevenths)`
calls `plan_form` and then `realise_plan`.

**`plan_form` decides the form:**
- **Exposition:** voice order; subject/answer alternation with a tonal answer
  (`tonal_answer`). `paced` adds a 1–3 bar codetta before the 3rd voice in
  ~65% of plans, matching Bach.
- **Middle section:** 2–3 key groups, from Bach-like distributions. Each group
  has 1–2 entries, sometimes with an in-key episode between them.
- **Episodes:** 3–6 bars. Most get a sequence type: `fifths`, `rising56` or `falling63`.
- **Strettos:** chosen with `stretto_options`, then `vet_strettos` keeps only
  exact or in-key copies with no forbidden rule and ≤ 10% harsh clashes.
- **Ending:** final entry, coda, pedals, cadences, Picardy third, dim7 into the
  final entry, climax target.

**`realise_plan` turns the form into per-16th arrays in the dict `p`:**
- **Written-in notes:** `pnote`/`grid`, forced by the sampler. These are:
  - all entries, transposed exactly (`plan.realise`, degree for degree; a bug
    before 2026-11-08 rotated the scale);
  - pedals and the climax note;
  - the episode motives (`episode_motives`: head, tail, inverted head or
    countersubject head; a leader and an imitating follower; voice-swapped
    repeats; false entries);
  - `_close_written_leaps`, which moves later written-in fragments by octaves
    so no leap over an octave lands on a written-in note.
- **Keys:** `key`, `next_key`, `to_key` per step.
- **Harmony:** `chord`, `next_chord`, `bass` per harmonic unit, from
  `harmony.plan_chords`. That's an HMM learned from Bach's chord labels (`labels.py`),
  constrained by:
  - the written-in notes;
  - cadence formulas;
  - sequence chord chains;
  - optionally `seventh_bonus` (`--sevenths`).
- **Copies:**
  - `copies` hold the countersubject restatements (soft, copy bias 8) and the
    sequence restatements (`hard` + `deg`: written in, diatonic).
  - `sequences` and `seq` hold the model-own sequence role.
- **Texture:** `active` (rest/sound per bar) and `silent` (until the first
  entry); `texture` holds active and sustain voices (`texture_plan`, paced).
- **Climax:** a soprano ceiling curve and the climax note.
- **Other features:** `to_cad`, `cad_key`, `to_entry`, `pedal`, `role`, `epc`.

`describe(form)` prints a plan; it's saved as `plan.txt` in each fugue's folder.

### 3.2 How the plan reaches the note model

Sources: `encode.py`, `train.py` (`build_sequence`, `_music_arrays`) and
`model.py` (`FugueGenerator.forward`). The plan is **not natural language and
not a single vector.**

**The sequence:**
```
<BOS> CORPUS NV METER MODE TONIC LEN PLAN_yes  SUBJ <subject as a 16th-grid line> /SUBJ  <SEP>
music, interleaved in time: step0 v1, step0 v2, …, step1 v1, …
```
Each music token is `NOTE_ON_<midi>`, `HOLD` or `REST`.

**The features:**
- Every position carries 24 integer features (`encode.FEATURES`); 0 means unknown.
- Each feature has its own `nn.Embedding(rows, 512)`, and **the embeddings are
  summed onto the token and position embeddings**.
- Features at input position *i* describe position *i+1*, the token being
  predicted.

**What the features hold:**
- **Time:** `voice`, `sub`, `beat`, `bar`, `prog`, `seg`.
- **Plan:**
  - `pnote` (written-in note per voice), `role`, `epc`;
  - `key`, `next_key`, `to_key`;
  - `chord`, `next_chord`, `bass`;
  - `to_cad`, `cad_key`, `to_entry`, `pedal`;
  - `seq` (sequence role per voice), `active`;
  - `area`, `next_area`, `to_area`, which are only used by the learned planner.
- Distances are log-bucketed: 0, 1, 2, 4, 6, 8, 12, 16 … 256 steps.

**The model:** 10 layers, d = 512, 8 heads, 2048 context. It was trained on
Bach plus the Baroque corpus, with plan dropout 0.3 and chord dropout 0.3.
Plan-following is learned correlation, not enforced.

**What the model never sees:**
- section type ("episode"), motive identity, sequence type, false-entry intent;
- the active/sustain texture plan;
- any per-voice melodic goal.

Those reach the music only as written-in notes or as sampler biases.

### 3.3 Sampler: `src/fugue_data/generator/sample.py`, `generate()`

Written-in tokens are forced. For free tokens the model's logits are adjusted:

**Soft pulls** (CLI flags in `compose2.py`):
- key bias, chord bias, beat chord bias;
- `--spin` (Fortspinnung: continue the voice's own figure from one beat earlier);
- `--function-bias` (7ths and leading tones; off in v7t);
- `--vl12`: no unisons on the beat, octave penalty, 3rds/6ths in two voices,
  bass-made suspensions (`VL12_*` weights);
- `--complement`: a third voice striking with two others pays;
- `--sustain`: off-beat attacks in sustaining voices pay;
- repeat penalty, climax ceiling, scale penalty.

**Hard bans** (`ParallelMask`):
- parallels; hidden fifths in any pair (`hidden5`);
- crossing; leaps over an octave or a major 7th;
- `--diss-rules`:
  - dissonances off the beat leave by step;
  - after a leap onto a dissonance the next note must step (`oblig_hard`),
    and the voice can't rest instead;
  - leaps land inside the key;
  - no altered note a semitone from a key note (in either direction);
  - in minor, never ♭6 with ♯6 or ♭7 with ♯7;
  - nothing may clash with a written-in leap or an entry's first note
    (`forced_leaps`, `hard_ban`, which outranks the other bans);
  - don't hold a note into a written-in one more than an octave away.

**Bar selection:**
- K = 8 particles per sample.
- At each barline, keep the particle with the lowest
  `rules_select.bar_score_v2`: the Bach rule checker in `bach_rules.py`,
  forbidden rules cost 20.
- Also in the score:
  - `- line_weight * line_score` (recurring figures);
  - the density target;
  - the log-probability as a tie-breaker.

**Afterwards:** `compose2` audits the result (forbidden-rule counts), repairs
it, renders wavs and writes `meta.json` (all settings plus `form`),
`forced.npy`, `plan_key.npy`, `generated_{1,2}.npy/.wav/.mid` and `plan.txt`.

### 3.4 The parked path: a learned, closed-loop planner

- `compose3.py`, `decisions.py`, `planner_llm_v3`: a Qwen3-4B LoRA that
  decides the next form element while the music is generated.
- It produced worse forms than the rule planner, because it learned from noisy
  trajectories (organ fugues, non-Bach pieces, unlabelled subjects).
- It's still the owner's long-term vision (memory `planner-vision`): a trained
  decision model that plans the next form element closed-loop, then RL on the
  owner's preferences.

---

## 4. What was fixed in this period (2026-11-07 to 11-13)

Each step is its own set on disk (`data/review/compositions_<name>`). Every
one was A/B'd by the owner.

| Set | Change (owner complaint → fix) |
|---|---|
| v7m | episodes worked from subject motives in imitation, voice-swapped repeats, false entries |
| v7s | Bach pacing: codettas in the exposition, a key every ~11 bars (Bach 14), written-in diatonic sequences (`--paced`) |
| v7h | "pseudo parallel fifths" → hidden fifths banned in every pair |
| v7k | **subject transposition bug** (`plan.realise` rotated the scale: WTC II/1's F became F♯) fixed; first dissonance rules |
| v7q | leap onto a dissonance → next note steps, no exception; climax note on a stable in-key chord tone |
| v7f | Fortspinnung (`--spin`, `--line-weight`): figure recurrence 18% → 31% (Bach 27%) |
| v7g | leaps stay in the key; no A♮ against A♭ in either direction |
| v7w | VL-12 (research by subagent, `research/bach_fugue_rules.md` §VL-12): octaves on the beat 20.6% → 15.8% (Bach 9.5%) |
| v7y | strettos vetted (diatonic copies had distorted the subject and clashed); no leaps over an octave into written-in notes |
| v7z | entries start in consonance (30% → 8%) |
| v7cr | complementary rhythm (`--complement`): every voice moving 28% → 21% of beats (Bach 15%) |
| v7cs | sequence copy bug (a raised note collapsed a turn into repeated notes); at most 3 statements |
| v7t | texture plan: two active voices, the others sustain (`--sustain`); BWV 543 "mindless" 3+ active voices 66% → 26% (Bach's 543: 37%) |
| v7v, v7d, v7x | not shown on the page: rule breaks over 0.2, or worse by the owner's criterion |

The owner's latest verdict (v7t): **no dissonance heard any more**, a big improvement.

---

## 5. Current flaws (what to work on)

### 5.1 In the owner's words

- **"No soul."** The music doesn't sound like four voices singing together.
- **Episodes lack a clear theme or direction.** Themes aren't developed; they're
  restated or fragmented without a sense of argument.
- **"Moving mindlessly"** (BWV 543 especially). This is better in v7t, but the
  active voices still wander.
- **"Some of the forms are not ideal and could have better directions."**
- **"A bit more sustain than short notes moving around."** v7t addressed it
  with the texture plan; the owner hasn't judged v7t on this yet.

### 5.2 What the measurements say

Measured on the 40-fugue set against Bach's 48 WTC fugues:

| Measure (tool) | v7t | Bach | Note |
|---|---|---|---|
| free voices: melodic steps (`lines.py`) | 65% | 71% | the lines zig-zag |
| notes in one direction before turning (`lines.py`) | 1.73 | 1.96 | the most direct "no direction" signal |
| figure recurrence within 4 bars (`lines.py`) | 28% | 27% | ok |
| beat dissonances that are suspensions (`beat_intervals.py`) | ~21% | 38% | Bach's main tension–release device on the beat |
| voice pairs at an octave or unison on the beat (`beat_intervals.py`) | ~15% | 9.5% | |
| beats with a tritone / dominant function (`function.py`) | ~8% | 21% | weak harmonic pull; `--sevenths` raised the planned 7ths but the notes didn't follow (cap not found) |
| harsh 2nd/7th time (`harsh.py`) | 8.0% | 8.9% | fine |
| active voices per beat 0/1/2/3+ (`activity.py`) | 9/33/46/13% | 19/23/39/18% | now slightly too static |

### 5.3 Structural causes (my diagnosis, untested)

1. **Open loop.** The plan never reacts to what the notes became. A plan
   decision that suits the subject in the abstract can be awkward against the
   actual counterpoint.
2. **No melodic goals.** The model knows the next cadence, entry and chord, but
   has no notion of where a line is going: a goal note, a registral arc, a
   phrase shape. Direction has to emerge from 16th-step choices.
3. **Local decoding.** Selection is per bar with an 8-particle beam scored by
   rule breaks. There's no lookahead over phrases and no reward for a line
   reaching somewhere. Hard bans fragment lines: the model's preferred
   continuation is often banned, and the next-best is musically arbitrary.
4. **Patch accumulation.** About 15 interacting sampler rules and biases, each
   tuned by a single A/B. They now constrain more than they guide. Some side
   effects are visible: the full-set VL-12 raised rule breaks, and fewer steps
   came with the texture plan.
5. **The model ignores form labels it never saw** (section type, motive,
   texture role, goal), and the representation is flat. There's no hierarchy:
   phrase, then harmony, then voice-leading skeleton, then diminution.
6. **The learned planner failed for lack of clean data.** It isn't
   architecturally bad. The rule planner's form is only "Bach-like on average".

### 5.4 Directions worth prototyping (pick, test, A/B)

- **Hierarchical generation.** Generate a voice-leading skeleton first, one note
  per voice per beat or half-bar (a "reduction"), with goal tones, cadences and
  suspensions planned. Then elaborate it into 16ths: diminution conditioned on
  the skeleton. Bach's lines are elaborations of a slower skeleton. Directions
  like "rising to a goal" and "suspension chains" are natural at the skeleton level.
- **Goal-note / contour conditioning.** Add per-voice features: target pitch,
  distance to the goal, contour class. Planner-made at training time from
  Bach's own reductions (e.g. phrase-end pitches), and retrain. Cheaper first
  test: a sampler pull toward a planned goal.
- **Phrase-level search** instead of bar-level selection. Beam or MCTS over
  2–4 bars, scored by a learned critic or reward model (trained on the owner's
  ratings plus Bach-vs-generated), with musical terms (line direction, goal
  reached, suspensions) instead of rule-break counts.
- **Fewer hand rules, more learning.** Fold the owner's rules into training
  data or a DPO objective (rule-clean vs rule-breaking continuations), so the
  model proposes good notes instead of the sampler banning bad ones.
- **Richer conditioning.** Give the model section type, motive id and texture
  role (active/sustain) as features. This needs labels on Bach: the texture
  role can be derived from activity, sections from `data/labels`.
- **Closed-loop planning, revisited.** Re-plan the next section after the
  current one is composed, with the rule planner's choices scored against the
  actual music, or the LLM planner trained only on clean WTC data plus
  preference RL.
- **Preference RL.** Keep collecting ratings (target ~200), write the npz→DPO
  loader and fine-tune. Add plan-level comparisons (two forms for one subject)
  for form preferences.

---

## 6. Key paths

| What | Path |
|---|---|
| this handoff | `/home/staircase/workspace/deep-fugue-generator/HANDOFF_ARCHITECTURE.md` |
| older handoff / full history | `/home/staircase/workspace/deep-fugue-generator/HANDOFF.md`, `/home/staircase/workspace/deep-fugue-generator/progress/generator.md` |
| rule planner | `src/fugue_data/generator/form_planner.py` (`plan_piece`, `plan_form`, `realise_plan`, `episode_motives`, `vet_strettos`, `texture_plan`, `_close_written_leaps`) |
| entry transposition, scales | `src/fugue_data/generator/plan.py` (`realise`) |
| harmony HMM | `src/fugue_data/generator/harmony.py`, labels in `src/fugue_data/generator/labels.py` |
| plan → features, token layout | `src/fugue_data/generator/encode.py` (`FEATURES`, `prefix_tokens`, `load_corpus`), `src/fugue_data/generator/train.py` (`build_sequence`, `_music_arrays`, `collate`) |
| note model | `src/fugue_data/generator/model.py`, config `config/generator_v7.yaml`, weights `data/models/generator_v7_dpo_b.pt` |
| sampler and rules | `src/fugue_data/generator/sample.py` (`generate`, `ParallelMask`, `_diatonic`, `line_score`) |
| bar selection scoring | `src/fugue_data/generator/rules_select.py`, rule checker `src/fugue_data/generator/bach_rules.py` |
| compose CLI | `src/fugue_data/generator/compose2.py` (DEFAULTS, flags) |
| learned planner (parked) | `src/fugue_data/generator/compose3.py`, `src/fugue_data/generator/decisions.py` |
| DPO | `src/fugue_data/generator/dpo.py` |
| sequences detector | `src/fugue_data/generator/sequences.py` |
| listening page builder | `src/fugue_data/generator/samples_site.py` → http://127.0.0.1:8777/generator.html |
| rating page | `tools/rating_server.py`, `tools/rating_page.html`, `src/fugue_data/generator/rate_pairs.py`, `tools/rating_backfill.py` → http://127.0.0.1:8791/; data in `data/review/rating/` |
| research (rules) | `research/bach_fugue_rules.md` (voice-leading rules incl. VL-12), `research/bach_fugue_techniques.md` (the owner's rules + add-ons file), `research/fugue_rules.md` |
| test-set scripts | `tools/metrics/compose_set.sh`, `tools/metrics/measure.sh` |
| metrics (all `bach` or `DIR…`) | `tools/metrics/`: `pace.py` (pacing), `beat_intervals.py`, `harsh.py`, `resolve.py`, `leapland.py`, `lines.py`, `activity.py`, `complement.py`, `durations.py`, `entryonset.py`, `hidden5.py`, `function.py`, `chromleap.py`, `xrel.py`, `rests.py`, `chordfit.py` |
| composed sets | `data/review/compositions_v7t` (current), `…_v7cs`, `…_v7cr`, `…_v7z`, `…_v7w`, `…_v7g`, `…_v7m`, `…_v7b` (old preferred v7) |

---

## 7. Practical tips

**Reading a passage the owner flags.** Print the notes per 16th with the
plan's sections and entries. A version of this script is in the session
scratchpad; rewrite it if it's gone.

```python
# usage: show.py <fugue dir> <version 1|2> <first bar> <last bar>
import sys, json, numpy as np; sys.path.insert(0, "src")
from fugue_data.generator.encode import NOTE0, MIDI_LO, STOI
d, ver, b0, b1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
f = json.load(open(d + "/meta.json"))["form"]; bar, beat = f["bar"], f["beat"]
g = np.load(f"{d}/generated_{ver}.npy"); N = "C C# D Eb E F F# G Ab A Bb B".split(); cur = [None] * g.shape[1]
for s in range(b1 * bar):
    att = [" "] * g.shape[1]
    for v in range(g.shape[1]):
        t = g[s, v]
        if NOTE0 <= t < NOTE0 + 88: cur[v] = MIDI_LO + t - NOTE0; att[v] = "*"
        elif t != STOI["HOLD"]: cur[v] = None
    if s >= (b0 - 1) * bar and "*" in att:
        print(f"bar {s // bar + 1} b{(s % bar) / beat + 1:.2f}", "  ".join(f"{a}{(N[x % 12] + str(x // 12 - 1)) if x else '-':5s}" for a, x in zip(att, cur)))
```

`forced.npy` in the same folder marks the written-in notes (≥ 0).

**Other tips:**
- **Bugs often hide in the planner, not the model.** Check `plan.txt`,
  `forced.npy` and `plan_key.npy` first.
- **A smoke test** is 2 subjects × 2 samples into `data/review/smoke_<name>`,
  then the metrics. Only then run the 40-fugue set.
- **New compose2 flags default off,** so older sets stay reproducible from
  their `meta.json`.
