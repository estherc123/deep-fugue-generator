# Generator track

## Requirements (owner, 2026-11-03)

Given only a subject, the generator writes a complete fugue in which:

- **R1 — Exposition.** The subject enters in every other voice in turn
  (answers at the dominant, tonal where needed), each entry sounding as the
  subject, against counterpoint in the voices already in.
- **R2 — Returns.** The subject keeps coming back through the piece, not just
  in the exposition: middle entries, a final entry in the tonic, possibly
  stretto.
- **R3 — Modulation.** Middle entries and cadences in related keys (relative,
  dominant, subdominant, ...), then a return to the tonic.
- **R4 — Sequence.** Episodes between entries built from sequenced material,
  usually derived from the subject or countersubject.
- **R5 — Not a copy.** Sounds like Bach without reproducing training pieces.

## Why v1 misses entries (diagnosis)

v1 is told *that* a voice is in a subject entry (the `role` feature) but never
*what* to play there, and only ~19 training fugues carry those labels. It has
to learn "role = subject, so reproduce the line in the prefix, transposed to
this entry's level" from a few hundred examples. It didn't. Nothing in v1
forces an entry either: the plan is a hint, not a constraint.

## Plan of record

The subject is known, so entries need not be learned at all. Split the job:

1. **Entry detector** (`generator/entries.py`). Finds subject entries
   (voice, onset, transposition, real/tonal) in all 48 fugues by matching the
   subject's interval pattern, validated against the 23 Algomus-labelled
   fugues. Gives every fugue a plan, roughly 2.5x the planned training data.
2. **Plan as notes, not just roles.** At entries the plan carries the actual
   pitches. Decoding writes them in as a hard constraint; the model writes the
   counterpoint around them. R1 and R2 then hold by construction, and a
   feature tells the other voices what the entering voice will play.
3. **Rule masking in decoding.** Tokens that would create a hard-rule
   violation (parallel 5ths/8ves, voice crossing, ...) are masked.
4. **Memorisation metric.** Longest shared interval run with the training
   set, compared against held-out Bach's own overlap.
5. **Plan generator** (R2, R3). For a new subject there is no Bach plan to
   borrow. Build one from the corpus' plan statistics: exposition order,
   middle-entry key areas and their order, episode lengths, final entry.
   Key areas set the cadence/key features, which drive R3.
6. **Sequences** (R4). Detect sequences in the corpus (a melodic/harmonic
   unit repeated at a transposition, 2+ times) and add them as a plan feature
   for episodes, so the model learns to write them when asked. Later, a
   reward term for them.
7. **Reward/steering** from the corrupted-pairs judge, once 1–6 exist.

## Status

- **v1** (2026-11-03): val ppl 2.37, test 2.36. Plan doesn't help (19 planned
  fugues). Samples: no copying, entries missing, 5–8 parallels each.
- **Steps 1–4 done** (2026-11-03):
  - Entry detector: 95% precision / 90% recall on plain entries vs Algomus;
    all 48 fugues now planned (36 train, was 19).
  - v2 adds entry-note features (`pnote`, `epc`) and a local-key feature
    (`key`, Krumhansl–Schmuckler per bar, relative to the tonic). Test fugue
    ppl 3.32 -> 2.82, but on notes outside entries the plan still doesn't help
    (3.24 with vs 3.09 without): the gain is the entries.
  - Decoding: entries forced from the plan, parallel 5ths/8ves masked.
    Checked by the rule engine: 0 parallels in all v2 samples (v1: 5–8).
  - Memorisation: held-out Bach shares runs of median 10 / max 14 intervals
    with training; v2 samples 5–9. No copying.
- **Steps 5–6 started** (2026-11-03):
  - v3 adds key look-ahead features (next key, distance to it); v4 adds
    per-voice sequence roles (`sequences.py`: unit of 1–4 beats stated 3+
    times at a consistent step; Bach's fugues: median 15% of the time).
  - Decoding: soft key bias (`--key-bias`; 3 is best so far) and forced
    sequence restatements (`--force-sequences`: the model's *own* unit,
    transposed diatonically). Plan-only CFG did not help.
  - On Bach's plans (v4, key bias 3, forced sequences): bars the plan puts
    away from home match 33–67% (v2: 0–33%); sequences cover 9–24% (v2: 0%;
    Bach 24–25%). Still 0 parallels; longest shared run 7–9.
  - `plan.py` + `compose.py`: a fugue from a subject alone. The form comes
    from a training fugue with similar subject length, rescaled; entries are
    the subject moved degree-for-degree into each entry's key. Tested on the
    held-out subjects of I/2 and II/19.
- **Hierarchical plan, steps 1–2 started** (2026-11-03). The owner judged
  the output still very bad and asked for a decision layer that chooses the
  big events (entries, sequences, modulations, other devices). Diagnosis: v2/v4
  samples generated under *Bach's own* plan also sound bad, so the bar-to-bar
  writing is the main problem, not only the form. Plan: three levels, each
  deciding for the one below: form planner (sections, entries, keys, cadences,
  texture) -> harmony planner (chord + bass per beat) -> note model.
  With ~130 fugues there is not enough data to learn the form level with a
  network; it will be fugue-form rules with choice probabilities counted from
  the corpus.
  - **Corpus expansion** (`src/fugue_data/baroque/`, owner's request): 15
    public repositories pinned by commit. 947 new pieces parse, 747 have voices
    clean enough for the note model, including **86 new fugues** (51 organ
    fugues by J.S. Bach, W.F. Bach, Krebs, Kellner, van Noordt; 16 Art of
    Fugue; 13 Frescobaldi; 2 Musical Offering; 4 Couperin): 134 fugues in all.
    Also Inventions and Sinfonias, 289 more chorales, Corelli, Vivaldi, Bach
    suites, Couperin. MuseData Corelli left out (restrictive licence);
    kern.humdrum.org was down. Training tokens 237k -> 1.42M. BWV 543 is test.
  - **Step 1: labels** (`labels.py`, data/labels/): chords per beat, cadences,
    pedals, texture, entries with stretto, countersubjects, sections. Checked
    against expert labels:
    | detector | reference | result |
    | --- | --- | --- |
    | chord root / bass | DCML Corelli (20.8k beats) | 74% / 88% |
    | chord root / bass | DCML Frescobaldi | 70% / 91% |
    | chord root / bass | DCML all (incl. solo violin/cello, 2-voice suites) | 59% / 72% |
    | cadences | Algomus WTC I (102) | precision 48%, recall 65% |
    | pedal points | Algomus WTC I (19) | precision 75%, recall 68% |
    | countersubjects | Algomus WTC I (174) | precision 52%, recall 59% |
    Weak where harmony is implied by one line (solo violin/cello: 39%).
  - **Step 2: chord layer in the note model** (v5): per-step chord, next chord,
    bass (relative to the tonic) and per-voice bar texture as plan features;
    detected cadences/pedals where no expert labels exist; chord dropout 0.3
    so the same model runs without the chord layer.
  - **v5 results.** Held-out WTC fugues, perplexity on free notes (outside
    entries): v4 3.22 -> v5 1.79 with chords, 2.01 without. Sampling under
    Bach's plan (I/2, II/17, BWV 543 bars 1-40; 3 samples each):
    | | chord root / bass match | key match (away bars) | notes/bar vs Bach |
    | --- | --- | --- | --- |
    | v4, key pull 3 | 0.22-0.31 / 0.29-0.37 | 0.33-0.67 | +0-25% |
    | v5 no chords, key pull 3 | 0.19-0.35 / 0.34-0.40 | 0.44-0.68 | -25 to +32% |
    | v5 chords, no key pull | 0.45-0.58 / 0.53-0.72 | 0.30-0.89 | -42 to +2% |
    | v5 chords, key pull 3 | 0.47-0.63 / 0.62-0.75 | 0.56-0.89 | -26 to +23% |
    The chord layer is followed: root agreement roughly doubles. Still 0
    parallels. Longest shared runs 7-17; one of 24 is a repeated pedal note
    (the memorisation metric should skip repeated-note runs). Density: too
    sparse on BWV 543 (11-17 vs 19.6), still too busy on II/17 with key pull.
  - Note: GPU 1's fan was unplugged during v5 training (93 C peak). After
    reconnecting: VRAM pattern test, compute check and load test clean (peak
    60 C), but one Xid 8 hang at 23:13 on 2026-11-03 during the first load test;
    9 later sampling jobs ran without errors. Watch for recurrence.
- **Voice crossing / repeated notes** (owner: "voice crossing ... a lot of
  repeated notes at once"). Not caused by the parallel mask (without it all
  three get worse). Causes: Corelli (violins cross 13.6%; WTC fugues 1.1%),
  Vivaldi (27% unisons, 23% repeats), and the key pull (repeats 5.6% -> 10.3%).
  Fix at decoding: `--no-crossing` (a free note stays between its sounding
  neighbours) and `--repeat-penalty 2`: crossings 3.8% -> 0.9%, repeats
  10.3% -> 2.9% (Bach 1.1% / 3.9%), key and chord agreement kept, density
  at Bach's level. Unisons still 4-5% (Bach 1.5%).
- **Models.** Held-out WTC free-note perplexity: v5 1.79; v6 (d512, without
  Corelli/Vivaldi, fugues x3) 1.90; v6b (v5 size, same data) 2.01; **v7
  (v5 data, d512) 1.76**. Dropping data hurt; the larger model helped.
- **Critic / reward model** (`critic.py`). Pairwise-trained encoder, real vs
  worse version of the same bars: 3,982 corrupted pairs + the generator's own
  continuations (`critic_negatives.py`, incl. continuations from the middle of
  each fugue). critic_v2: v5 fugue output vs Bach 74% (validation, ~200
  pairs; v1 with fewer fugue examples: 53%); corrupted test pairs 75%.
  Plan agreed with the owner: (1) critic held-out check, (2) blind A/B of the
  critic's best vs worst of 8 (`critic_ab.py`, 16 cases on test fugues), (3)
  DPO with critic-chosen pairs + Bach continuations, KL to the reference,
  (4) refresh the critic on the new model's output and repeat; GRPO only
  after the critic survives a refresh.
- **Blind test of the critic** (owner, 16 cases): the critic's pick was
  preferred 9/16 (p = 0.40). The critic does not match the owner's ear and is
  not used for training. Owner's notes: 16B "really good", clear improvement
  over earlier versions, but even the better side often has awkward places;
  continuations start close to Bach and get progressively worse.
- **Drift** (`drift.py`, 10 test fugues x 4 samples, 24 bars from mid-piece):
  chord agreement with the plan falls from ~75% to ~55% over 20 bars and the
  model's own surprise rises above its level on Bach; lower temperature does
  not stop the harmonic drift. Fixes: `--chord-bias` (notes of the planned
  chord get a bonus) holds agreement at 66–86% (1.5) / 72–95% (3) through 24
  bars, with fewer harsh dissonances than Bach at 3; and DPO (`dpo.py`) with
  Bach's continuation preferred over the model's (no critic): small further
  gain. Pending owner blind test: data/review/ab_v7_vs_new (v7 T1.0 vs
  v7-DPO T0.85 chord bias 1.5), `python -m fugue_data.generator.ab serve`.
- **Autonomous session, 2026-11-04** (owner away ~20 h; goals: Bach's rules
  forbidden except ~once per five fugues; Bach's "icing" baked into a
  decision model; keep iterating; nothing destructive, nothing posted).
  - Research (two subagents): research/bach_fugue_rules.md (operational
    rules, severities, Bach exceptions, the 15 most audible errors) and
    research/bach_fugue_techniques.md (form proportions, key plans, stretto
    statistics from McDonald 2019, decision rules for a planner).
  - `bach_rules.py`: the research rules as a grid checker, calibrated on 134
    fugues (research/bach_rule_rates.json). FORBIDDEN: parallel 5ths/8ves in
    any motion, outer hidden 5ths/8ves, unresolved leading tone in outer
    voices at V-I, augmented 2nd, doubled leading tone, leaps of a major 7th or
    over an octave, bass crossing, range, final cadence. Others must stay at
    or under Bach's rate (strong-beat unresolved dissonance, chordal 7ths,
    minor-7th leaps, same-direction leaps, long crossings, spacing, cross
    relations).
  - The old parallel mask was leaky: contrary-motion and off-beat parallels
    passed (81 / 19 per 100 bars of octaves / fifths). Now strict.
  - Sampler (`generate`): masks for the forbidden rules, including leaps into
    written-in notes and parallels into them; step-resolution obligation for
    beat dissonances; bass consonance with written-in notes that cannot
    resolve; bar-by-bar selection over K=8 candidates by the weighted rule
    cost, with a density target (fewer notes otherwise always wins).
  - `harmony.py`: chord HMM (root rel. local key, quality, inversion) fitted on
    958 pieces; constrained by cadence formulas, sequence root patterns, pedals.
  - `form_planner.py`: exposition with a tonal answer; middle entries in related
    keys with voice rotation; episodes with sequences (descending fifths,
    rising 5-6, falling 6-3) and the next entry's voice resting; stretto only
    when the subject passes the checker against itself; inversion; dominant
    pedal; final entry in an outer voice; tonic-pedal coda; deceptive cadence,
    Neapolitan, vii°7 into the final entry; Picardy third; written-in final
    chord; countersubject (the line against the answer) restated against later
    entries, alternating above/below; soprano climax at 0.80-0.90.
  - Copies (sequences, countersubject) are soft (+8 logits), not written in:
    literal copies landed in other harmonies and caused most unresolved
    dissonances (26 of 41 on one piece); soft copies keep ~75% of countersubject
    notes and ~64% of sequence notes with dissonance at Bach's rate.
  - `compose2.py`: subject -> plan -> generation -> audit; `review_compositions.py`
    checks cadence realisation, chord agreement, copy adherence, density,
    texture and climax position.
  - Fixes found by reviewing output: the sampler drifted toward sparse music
    (fewer notes = fewer rule breaks; held notes = more probable) -> density
    target from the subject's rhythm; a fixed final-chord voicing caused
    octave leaps and parallels -> pitch-class constraint that overrides other
    bans; free notes leapt into written-in entries -> look-ahead; unisons 4.8%
    (Bach 1.5%) -> neighbour-unison penalty (2.1%).
  - `repair.py`: proofreading pass; tries nearby pitches for the free notes
    involved in each remaining forbidden break (7 notes changed in 20 fugues).
  - **Result** (10 held-out subjects x 2 samples, compositions_v3): 1
    forbidden break in 20 fugues (0.05 per fugue; target 0.2). Strong-beat
    unresolved dissonance 14.7 / 100 bars (Bach 30.6), cross relations 9.9
    (10.2), same-direction leaps 2.3 (11.8). Planned cadences realised 82%,
    countersubject notes kept 66%, sequence notes 74%, density 24.0 vs Bach
    21.2 notes/bar. Model surprise is flat over the piece (no late drift).
  - Long form (`--groups 7`, counter-exposition, two strettos when
    admissible): 107-bar fugue on the BWV 543 subject, 0 forbidden breaks in
    2 samples, cadences 78-89%, climax at 0.83; mid-piece surprise ~0.8 vs
    Bach ~0.65, recovering in the final section; density too high (29 vs 19).
  - Tried and dropped: DPO on rule pairs (clean vs free continuations) did not
    change the model's unmasked rule-break rate (71 -> 74 / 100 bars); the
    masks remove only 4.5% of probability mass per decision, so distilling the
    rules into the model has little to gain.
  - Owner blind tests ready: http://127.0.0.1:8780 (old v7 T1.0 vs current
    pipeline, `ab serve --name old_vs_rules --port 8780`); listening page
    filters "composed v3 (planner, latest)".
- **v4 (latest)**: climax note written into the plan (in window 27/40, was
  17/40), density target capped (22.1 vs Bach 21.2 notes/bar); 39/40 fugues
  free of forbidden breaks. No copying: longest run shared with training
  (model-written notes) median 12 / max 16, held-out Bach median 14 / max 32.
  Original subjects (compositions_original, 3 subjects x 2): 0 forbidden.

- **v5: keys after the first entry** (owner: "the keys are a bit off right
  after the intro subject"). Two bugs in the chord plans: (1) sequential
  episodes wrote their chain in the target key's scale but applied it relative
  to the previous key, shifting every chord by the key distance (I/2: B major
  and A-flat minor planned in E-flat major); (2) the chord HMM, fitted on ~75%
  accurate labels, sampled out-of-key chords (E minor in G minor, minor v as
  the dominant). Fixes: chain roots converted to the local key frame and
  sequential episodes pivot at their start; a key vocabulary prior (diatonic +
  secondary dominants / leading-tone chords / Neapolitan; V not v in minor);
  the tonal answer's head harmonised in the tonic. Music chords in the
  planned key 86.5% -> 90.0% (Bach 84.6%), in the 6 bars after the first entry
  83.9% -> 87.5%; 40/40 fugues free of forbidden breaks; cross relations 8.8
  -> 6.2 per 100 bars.

### How to compose

    # from your own subject (pitch:quarters), key given as tonic pitch class
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m fugue_data.generator.compose2 \
        --subject "D4:1 A4:1 F4:1/2 E4:1/4 D4:1/4 C#4:1/2 D4:1/4 E4:1/4 F4:1/2 G4:1/2 A4:1 D4:1" \
        --meter 4/4 --mode minor --tonic 2 --voices 4 --samples 2 --name my_fugue
    # longer form (BWV 543 scale): add --groups 7
    # from the subject of a corpus fugue: --subject-from bach_wtc1_fugue_02
    # output: data/review/compositions_v2/<name>/ (wav, mid, plan.txt, meta.json with the audit)

- **Open:**
  - (Done 2026-11-04: tonal answers and countersubjects in form_planner.)
  - Compositions take one template's form: limited variety, and few planned
    sequences when the template has few (II/19 composition: 1).
  - Density runs ~15–25% above Bach with key bias 3.
  - Older open items below.
  - R3 is weak: samples follow the planned key path in only ~30–50% of bars
    and drift home (II/17: Bach visits vi, iii, ii; samples mostly stay in I).
    Next: classifier-free guidance on the plan (plan dropout already trains
    the unconditional model), then a key-agreement steering term.
  - R4 not started (sequence detection + feature).
  - R1/R2 for a *new* subject need the plan generator (step 5); today's
    entries come from a Bach piece's plan.

## v6: the answer entry (2026-11-04)

Owner: "right after the subject entry, when the second voice joined, it becomes very dissonant".
Causes found in the I/2 plan: (1) the answer's opening was kept in the tonic for a fixed quarter
of the subject even when the answer is real, so the free voice used B natural against the
answer's F#; (2) chord planning only checked entry notes struck on the beat (B-flat and E-flat
chords under G-F#-G); (3) the raised-6th, Neapolitan and major-tonic chords in the vocabulary.
Fixes: `tonal_head` (the tonic covers only the notes the tonal answer changed), off-beat entry
notes scored (`EMIT_WEAK_NCT`, `AUG2_CLASH` for the leading tone over the 6th degree),
`EMIT_NCT` 0.15 -> 0.05, a narrower minor/major vocabulary, and a bar-selection cost
(`EXPOSED_W` 1.5) for dissonant beats when exactly two voices sound.

| 40 fugues | v5 | v6 (plan only) | v6x (+ exposed cost) | Bach |
|---|---|---|---|---|
| answer region, strong beats dissonant | 0.34 | 0.30 | 0.21 | 0.20 |
| two-voice beat onsets dissonant (whole piece) | 0.21 | 0.20 | 0.06 | 0.18 |
| chords in planned key | 90.0% | 89.6% | 90.9% | 84.6% |
| forbidden breaks | 0 | 1 | 1 | |

Two-voice consonance now overshoots Bach (0.06 vs 0.18); lower `EXPOSED_W` if it sounds bland.

## v7: the owner's marked spots (2026-11-04)

The listening page's play line is now draggable, with a readout (set, piece/seed, version,
bar, beat, time). The owner marked 7 spots that sounded off-key or dissonant, mostly in minor fugues:

| Spot | Cause | Fix |
|---|---|---|
| O08C bar 29 | a middle-section answer is written in the dominant of the group key, but the key plan said the group key (A minor entry against D minor voices) | local answers' spans planned in the dominant |
| I/2 bar 29 | stretto follower transposed chromatically (B-flat minor against F minor) | `diatonic_shift`: the follower moves by scale steps in the leader's key (also in `stretto_options`) |
| I/2 bar 3, II/22 bar 17 | stray chromatic notes (B natural in G minor, G natural in D-flat): the Krumhansl key pull barely penalises them in minor | `scale_penalty` 3.0: notes outside the key's scale (all three minor forms), the planned chord and the key a quarter ahead |
| I/2 bar 5 | bass ignoring the planned chord under the subject (F under B natural) | `beat_chord_bias` 0.75 on quarter onsets |
| I/2 bar 4.9 | entry on a pickup with a B natural under a planned B-flat chord | `CHROM_CLASH`: chords a semitone from a foreign entry note |

| 40 fugues | v5 | v6x | v7b | Bach |
|---|---|---|---|---|
| beat onsets with a semitone clash | 7.4% | 7.9% | 6.3% | 7.0% |
| free notes outside the planned key | — | 0.9% | 0.4% | 5.9% (vs labelled keys) |
| music chords in planned key | 90.0% | 90.9% | 92.8% | 84.6% |
| in-key, 6 bars after first entry | 87.5% | 88.6% | 92.8% | |
| chord agreement with plan | 0.57 | — | 0.65 | |
| cross relations / 100 bars | 6.2 | 4.8 | 2.6 | 10.2 |
| forbidden breaks | 0 | 1 | 1 | |

## v7c: unisons (2026-11-05)

Owner: II/22 seed 1 bars 29-32 "sounds really weird". At bar 32 the alto's entry sits in the
tenor's register (Ab3-Db4); the tenor, not allowed to cross, shadowed it in unison (17.5% of
neighbouring pairs in bars 32-33) while two voices rested. Generated unisons were 3.1% of
neighbouring sounding pairs over 40 fugues, Bach 1.55%. `UNISON_PEN` 1.5 -> 3.5.

| 40 fugues | v7b | v7c | Bach |
|---|---|---|---|
| neighbour-pair unisons | 3.1% | 2.0% | 1.55% |
| semitone clash per beat | 6.3% | 6.4% | 7.0% |
| chords in planned key | 92.8% | 92.3% | 84.6% |
| forbidden breaks / fugue | 0.03 | 0.07 | target <= 0.2 |

Still open in that passage: the episode jumps to VII at its first bar (sequential episodes pivot
at their start), and the texture is denser than Bach's (22.5 vs 17.3 notes per bar; inner voices
rest 9-14% vs 20-32%).

**Owner verdict (2026-11-05):** v7 sounds "much more pleasant and musical" than v7c. `UNISON_PEN`
back to 1.5 (code reproduces v7). Lesson: a global weight that moves a metric toward Bach can hurt
the sound; fix the bar-32 shadowing locally instead. Handoff for the next session: `HANDOFF.md`.

## v8p: key areas and a decision-model planner (2026-11-06)

Owner's plan: a trained decision model (with some thinking ability) plans the
next form element from what has been planned and what has actually been
composed; one model reads the past key areas, the current key area, and the
elements in it. Later: RL from the owner's preferences.

**1. Key areas are measured, not guessed** (`keyareas.py`, `tools/metrics/keyregions.py`).
The note model's `key` feature (`local_keys`, a 3-bar Krumhansl window per bar)
changes about every 2 bars on Bach: every tonicization counts as a key change.
New: per-bar Krumhansl scores, Viterbi with a cost for changing key (more for
distant keys) and a bonus for a detected cadence. Calibrated on the DCML experts'
`localkey` labels (457 Baroque pieces, 17k bars): 72-73% of bars right vs 53% for
the bar-wise window, 0.8 changes/10 bars vs the experts' 0.83. On fugues the
switch cost is lowered to 1.5 (fugues modulate more; matches 63% of the Algomus
expert cadence keys vs 57% at 2.0). An entry-level bonus (an entry names its
key) made it worse and is off.

| per 10 bars / median region | Bach fugues | v7 (40 fugues) |
|---|---|---|
| `local_keys` (the training `key` feature) | 4.20 / 2 bars | heard 3.19 / 2 |
| key areas (keyareas) | 1.07 / 6 bars | heard 1.00 / 7 |
| v7's planned `key` (template + answers + episode pivots) | | 1.99 / 4 (28% of regions <= 2 bars) |

The music v7 makes already moves between key areas at about Bach's pace; what
was off is the conditioning: trained on a key that jumps every 2 bars, fed a
plan in between.

**2. Note model v8** (`config/generator_v8.yaml`): v7's data, size and training
plus three features, `area`, `next_area`, `to_area` (the key area from
`keyareas`, and a warning of the next real modulation). `key` stays the local
key (the tonicization). `key_dropout` 0.25 trains it to work from the area
alone. Validation ppl 1.508 (v7 1.514); WTC free notes 1.531 (v7 1.500).
`generator_v8_dpo.pt`: the same DPO as v7_dpo_b (Bach's continuation preferred,
lr 5e-7, kept at step 50). Old checkpoints ignore the new features.

**3. The decision language** (`decisions.py`). One line per decision:
`LENGTH`, `AREA <numeral>`, `ENTRY v= kind=subject|answer|inverted|stretto [d= iv=]`,
`EPISODE bars= seq= rest=`, `CADENCE PAC|IAC|HC`, `PEDAL tonic|dominant bars=`,
`CODA bars=`. The note model's `area` changes only at AREA; an answer inside
an area is a tonicization (its span's local key is the area's dominant).
A `Timeline` places decisions in time, refuses illegal ones, writes the
state text the planner reads, and turns the decisions into the `form` that
`realise_plan` already takes (so realisation, harmony planning and the sampler
are unchanged; plan_form's template path reproduces v7b exactly). Bach's
trajectories come from the labels: 120 fugues (101 train / 9 validation / 10
test), 4.6k decisions; key areas from keyareas, an area boundary inside an
episode splits it (EPISODE, AREA, EPISODE: the episode carries the modulation),
transient areas fold into the next. Bach per fugue: 8.6 areas (0.86 changes/10
bars, median 6 bars), 2.6 entries per area, episodes 41% of bars.

State text (what the planner reads, every decision): subject, voices, meter,
planned length and position; every key area so far (key, bars, entries,
episodes, its cadence); the current area (fifths from home, farthest so far,
bars in it) and its elements; entries per voice; and in the closed loop a
"Heard:" line, the key area the composed music actually sounds in (keyareas on
the notes) vs the planned one.

**4. The planner** (`llm_planner.py`): Qwen3-4B (Apache-2.0, has a thinking
mode), LoRA r=32, imitation of Bach's decisions, 3 epochs (33 min, GPU 1).
Targets carry an empty <think></think>: there is no reasoning to imitate yet;
the slot is for RL on the owner's preferences later. Held-out decisions
(validation fugues, greedy): the right kind of decision 59%, exact line 21%
(voice choices are free; CADENCE/PEDAL are rarely predicted greedily). Sampled
at T=1.0 (T<1 sharpens an imitation policy into ENTRY/EPISODE loops; a first
T=0.8 piece did exactly that), plans for the 10 test subjects x 2 seeds
(`plan_dryrun.py`, `planstats.py`):

| per fugue | LLM plans T=1.0 | Bach | v7 template |
|---|---|---|---|
| key-area changes / 10 bars | 0.68 | 0.86 | 0.89 |
| median area | 6 bars | 6 bars | (mean 9) |
| entries per area | 3.6 | 2.6 | 1.9 |
| answers / strettos | 0.2 / 0.8 | 1.8 / 1.3 | 2.9 / 0.5 |
| episodes, share of bars | 38% | 41% | 40% |
| pedals | 1.3 | 1.3 | 0.6 |

Safety rails (Timeline.legal): no CODA before 75% of the planned length (one
dry-run plan ended at bar 20 of 56), a stretto must start inside the entry it
follows; `prune_strettos` checks a stretto against every entry it overlaps
(not only its leader) and drops it if every octave placement breaks a
forbidden rule (a three-voice stretto chain gave written-in parallel octaves);
past 130% of the planned length a rule fallback steers home and ends.
Length is the caller's choice (`--bars`, default: the template plan's length
for that subject and seed, for a like-for-like A/B): left to the planner it
chose 103 bars for I/2's 2-bar subject (the training set's organ fugues are long).

**5. Closed loop** (`compose3.py`). The planner commits element n+1; the note
model composes up to the bar where n+1 starts (the lookahead features already
point at it); the planner reads the piece again, with the heard key, and
decides on. Each sample is its own piece with its own plan
(`<name>v<k>/generated_1.*`). Replaying Bach's own II/22 decisions through it
(v8): 105 bars, no forbidden break.
Fixes found on the way: a decision-plan stretto follower was not placed in its
own register (a bass entry at soprano pitch: 11 bass crossings) -> `_place`;
the sampler's parallel mask started each chunk with no memory -> `warm_mask`
(replays the last 2 bars; opt-in, compose2 unchanged); a coda straight after
an AREA decision (no final entry in the home key: 2 weak final cadences) ->
CODA needs an entry in the final home area; `review_compositions` reads a
compose3 plan back instead of re-planning.

**6. Results** (10 held-out subjects x seeds 1, 2 x 2 samples; each compose3
sample has its own plan; lengths = the template's; 13 min per set on 2 GPUs):

| 40 fugues | v8p3 (planner + v8) | v7p3 (planner + v7 notes) | v7b (template, preferred) | Bach |
|---|---|---|---|---|
| forbidden breaks / fugue | 0.07 | 0.07 | 0.03 | <= 0.2 |
| heard key area = planned (bars) | 83.7% | 83.3% | 76.9% (vs planned key) | |
| heard key-area changes / 10 bars | 0.79 | 0.69 | 1.10 | 1.07 |
| planned area changes / 10 bars | 0.73 | 0.70 | 0.89 | 0.86 |
| entries per area / strettos per fugue | 3.5 / 0.3 | 3.8 / 0.5 | 1.9 / 0.5 | 2.6 / 1.3 |
| episodes, share of bars | 31% | 31% | 40% | 41% |
| chords in planned key | 92.5% | 91.5% | 92.8% | 84.6% |
| semitone clash per beat | 5.3% | 6.8% | 6.3% | 7.0% |
| two-voice dissonant beats | 0.038 | 0.046 | 0.059 | 0.18 |
| free notes out of key | 0.66% | 0.76% | 0.42% | 5.9% |
| neighbour unisons | 2.73% | 2.78% | 2.78% | 1.55% |

Reading: the planner's key areas are followed more closely (84% vs 77%), with
v7's notes as well as v8's, so that gain is the planner's (key changes only
where it decides; no answer-span or episode-start jumps). It modulates less
often than Bach (0.73 vs 0.86 planned) and stays longer in each area (3.5
entries per area vs 2.6), with fewer episodes (31% vs 41%) and few strettos
(0.3 vs 1.3: stretto_options is narrow and prune_strettos drops chains). The
note-level metrics hold. Not yet heard by the owner: page sets "composed v8p
(new planner, v8 notes)" and "composed v7p (new planner, v7 notes)" next to
"composed v7 (preferred)".

**Open:**
- Imitation only: Bach's trajectories never disagree with what they "hear"
  (the plan is read off the music), so the planner has never seen drift and
  has not learned to react to the Heard line. That needs the owner's
  preferences (RL/DPO on decisions) or synthetic drift.
- The thinking slot is empty (no reasoning to imitate). Options: let RL use it,
  or distil short rationales.
- Trajectory extraction: in 29 of 120 Bach fugues the last area boundary falls
  after the final entry (so CODA follows an AREA with no entry): snap it to the
  final entry's start before retraining.
- Pacing knobs if the owner wants more motion: sample the AREA decision with a
  higher temperature, or add Bach's modulation rate to the state text.
- LENGTH is the caller's (`--bars`); left to the model it overshoots on short subjects.

**7. Planner v2: cleaner trajectories** (`data/models/planner_llm_v2`).
Extraction drifted from Bach's timing (entry starts off by a median 0.5 bar,
p90 3.9 bars: episode lengths rounded independently). `replay` now sets each
episode's length from where the timeline actually is (median drift 0, p90 1.4),
the final home area moves before the final entry group (CODA now in 118/120
trajectories, was 82-100), and the 75% rail is not applied to Bach's own
endings. Retrained the same way (val loss 0.379). Two more rails from its
first set (v8p4: 9 breaks, one piece with 22 range breaks): `prune_strettos`
may not move a stretto out of its voice's register, and a dominant pedal after
the final entry is dropped (pedals end before the final bar: 4 final cadences
had the bass on V).

| 40 fugues | v8p2 = compositions_v8p5 (planner v2 + v8) | v8p3 (planner v1 + v8) | v7b | Bach |
|---|---|---|---|---|
| forbidden breaks / fugue | 0.05 | 0.07 | 0.03 | <= 0.2 |
| planned area changes / 10 bars | 0.97 | 0.73 | 0.89 | 0.86 |
| heard key-area changes / 10 bars | 0.89 | 0.79 | 1.10 | 1.07 |
| heard area = planned | 81.9% | 83.7% | 76.9% | |
| entries per area / answers / strettos | 3.1 / 1.5 / 0.8 | 3.5 / 1.4 / 0.3 | 1.9 / 2.9 / 0.5 | 2.6 / 1.8 / 1.3 |
| episodes, share of bars | 22% | 31% | 40% | 38% |
| semitone clash per beat | 5.8% | 5.3% | 6.3% | 7.0% |
| neighbour unisons | 2.45% | 2.73% | 2.78% | 1.55% |

v2 paces key areas like Bach and uses stretto more, but writes fewer episode
bars (22% vs 38%): its episodes are short. On the page as "composed v8p2
(planner v2, v8 notes)".

## v9p: a real exposition, a planner with memory, a note model with memory (2026-11-06, evening)

Owner's verdict on the v8p sets: **v8p2 sounds much better than v8p** (v8p
"still a bit bad"). Two complaints about v8p2: (1) it does not understand the
exposition: other voices come in playing free material right after the first
subject, where Bach keeps every voice silent until it enters with the subject;
(2) the subject comes back far too often in a short time; the planner needs a
memory of what large-scale elements already happened.

**Rules.** A research pass wrote `research/fugue_rules.md`: Bach's fugue
conventions (STRICT / TYPICAL / STYLISTIC, sources inline, section 9 = 32
checkable rules). `tools/metrics/formrules.py` checks the form rules on
decision timelines, Bach's trajectories against a set (the share of pieces
satisfying each). Several "STRICT" textbook rules do not hold in the labelled
corpus (no voice twice in a row: Bach 49%), so only the exposition rules
became hard constraints; the rest are measured.

**Diagnosis.** (1) The trajectories taught a wrong exposition: the key-area
segmenter read the answer's dominant as a new area, so half the Bach
trajectories had `AREA v` inside the exposition, and the answers were labelled
"subject" (in that area's key); `to_form` then counted only the entries before
the first AREA as the exposition, so the voices after it were `active` from bar
1 and played free notes (6.8 bars per piece on average before their entry).
(2) After the exposition the subject sounded 67% of the time in v8p2 (Bach
45%), with runs of up to 14 back-to-back entries.

**Fixes (planner, `decisions.py`).**
- The exposition is a phase of the timeline: until every voice has entered,
  AREA, PEDAL and CODA are illegal, each ENTRY must be a voice that has not
  entered, the kinds alternate subject / answer, and an EPISODE is a codetta
  (at most max(2, subject bars + 1) bars).
- Bach's trajectories: the first entry of each voice is the exposition (S A S
  A by position), key areas inside it fold into home; the 32 labels where a
  voice repeats before all have entered (missed entries) are dropped (88
  trajectories remain, 73 train).
- Memory in the state text: an "Exposition in progress / Exposition: bars,
  order" line, a one-line **form so far** for the whole piece (`i: E E E S ep1
  cadPAC | v: A ep2 | ...`), and a line on the music since the exposition (how
  many entries, the share of time the subject sounded, episode bars, how long
  ago the last entry ended, inversions so far).
- Inference rails (not applied to Bach's own trajectories): after the
  exposition, no fourth non-stretto entry since the last episode, and no entry
  right after another while the subject has sounded > 60% of the time since
  the exposition. (`--no-rails` to switch off.)
- Planner v3 (`data/models/planner_llm_v3`): retrained on these states, val
  loss 0.372 (v2 0.379).

**Fixes (notes).** On the decision-planner path every voice is hard-silent
(forced REST, `p["silent"]`) and `active`=rest until its first planned entry;
in the closed loop a voice whose entry is not planned yet is silent through
what is being composed (the first set, v9p1, missed this: 5 bars of free notes).

**Note model v9: a memory window** (`config/generator_v9.yaml`). The note
model's context is 2048 tokens: 27 of the 40 test fugues are longer than it
(up to 3x), so their final sections could not see the exposition (only the
subject in the prefix). v9 is v8 trained with 80% of crops laid out as
[prefix][the opening 25% of the music room][the most recent steps]; sampling
uses the same layout once the window would slide. Val ppl 1.497 (v8 1.508);
on the late parts of long held-out pieces (`tools/metrics/latewin.py`) 1.542
with the memory vs 1.551 for the same model without it (v8 1.559). Then the
same DPO as v8 (`generator_v9_dpo.pt`).

| 40 fugues | v9p (= compositions_v9p2: planner v3 + v9) | v8p3 (= compositions_v8p6: planner v3 + v8) | v8p2 (compositions_v8p5) | Bach |
|---|---|---|---|---|
| forbidden breaks / fugue | 0.10 | 0.075 | 0.05 | <= 0.2 |
| free bars before a voice's first entry | 0.0 | 0.0 | 6.8 | 0 |
| exposition S/A alternation (pieces) | 100% | 100% | 8% | 100% |
| area changes inside the exposition | 0 | 0 | 0.97 | 0 |
| subject sounding after the exposition | 44% | 44% | 67% | 45% |
| longest run of back-to-back entries (mean / max) | 1.9 / 3 | 1.9 / 3 | 4.0 / 14 | 2.5 / 16 |
| <= 2 entries between episodes (pieces) | 85% | | 32% | 75% |
| every voice states the subject >= 2 times | 57% | | 72% | 80% |

Open: some voices state the subject only in the exposition (57% vs Bach 80%);
strettos are rare (the rails do not block them; the planner rarely asks);
episodes are still often 1 bar.

Note-level metrics (measure.sh): v9 notes are worse than v8 notes under the
same planner v3, so v9's memory window costs local quality for now:

| 40 fugues | v9p (v3 + v9) | v8p3 (v3 + v8) |
|---|---|---|
| chords in planned key | 91.2% | 92.2% |
| semitone clash / beat | 6.6% | 4.95% |
| free notes out of key | 0.69% | 0.68% |
| unison% / repeat% | 2.72 / 5.27 | 2.64 / 3.43 |
| crossings | 0.33% | 0.23% |

Until the owner hears them, prefer v8p3 (planner v3 + generator_v8_dpo) as the
candidate; compose3 defaults to v8_dpo again; pass
`--model data/models/generator_v9_dpo.pt` for v9.

## v7m: episodes worked from the subject (2026-11-07)

Owner on v8p3 (planner v3): "very bad form", and still not better than v7.
The example (WTC I/3 subject, s2): after the exposition the planner chained
five key areas of episodes with no entry at all (23 bars of free counterpoint).
Its imitation data teaches that: half the trajectories are organ fugues and Art
of Fugue pieces whose second subjects are unlabelled, so long stretches look
subject-free (longest gap: WTC mean 3.2 subject lengths, the rest 5.6, max 24).
Bach's WTC fugues change key area a median 4 times (p25 3, p75 6, about 3.6
distinct keys); v7's rule planner (2-4 groups + the return) is already there.

The owner's point: even where Bach has no full entry, the episodes are made of
the subject, varied and interwoven (research/bach_fugue_techniques.md 2.5-2.7,
C9-C12). Built on the v7 path (`compose2 --motives`, `episode_motives` in
form_planner.py; plans without the flag are identical to v7b, checked):
- fragments: the subject's head, tail and inverted head (1-2 beats; written in
  as fixed notes), and the countersubject's head (what the model wrote against
  the exposition's answer, restated as a soft copy);
- every episode of 2+ bars: a leader states the fragment in each bar but the
  last (the approach to the next entry), on the planned chord's root (so it
  rides the sequence), and a second voice imitates it half a bar later;
  episodes of 3+ bars always get a sequence type (descending fifths 0.5,
  rising 5-6 0.25, falling 6-3 steps 0.25);
- variety: episodes cycle through the fragments and rotate the voice pair;
  with p 0.3 an episode repeats the previous one's fragment with the voices
  swapped; before an entry, with p 0.5, a head-only false entry late in the
  last bar in a voice other than the entering one.
Set: `compositions_v7m` (v7 notes, v7 planner, --motives).

| 40 fugues | v7m (--motives) | v7b | Bach |
|---|---|---|---|
| forbidden breaks / fugue (review audit) | 0.07 | 0.03 | <= 0.2 |
| chords in planned key | 92.2% | | 84.6% |
| semitone clash / beat | 7.5% | 6.3% | 7.0% |
| free notes out of key | 0.32% | | 5.9% |
| unison% / repeat% / cross% | 2.64 / 3.90 / 0.43 | 2.78 / - / - | 1.55 |

The written-in fragments add some clashes (now at Bach's rate). Waiting on the
owner's ear: "composed v7m (v7 + subject-worked episodes)" vs "composed v7 (preferred)".
