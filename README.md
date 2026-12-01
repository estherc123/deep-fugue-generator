<div align="center">

# deep-fugue-generator

**Give it a melody. It composes a whole fugue in the style of J. S. Bach.**

A form planner, a harmony planner and a transformer write three- and four-voice fugues,<br>
from the first lone voice to the final cadence.

<a href="docs/media/fugue-a-minor.mp4"><img src="docs/media/fugue-a-minor.gif" width="840" alt="Scrolling piano roll of a four-voice fugue in A minor, the bass entering with the answer"></a>

**[▶ Watch and listen with sound](docs/media/fugue-a-minor.mp4)** (2:51)

</div>

## What is this?

A fugue grows out of one short melody, the **subject**. One voice states it alone, the others
join in turn, and it then travels through new keys while every voice keeps singing its own line.
It is one of the strictest forms in Western music, and Bach is its master.

This project writes new ones. You supply the subject, and it produces:

- **An exposition:** every voice enters in turn with the subject or its answer.
- **A journey:** middle entries in related keys, joined by episodes spun from fragments of the subject.
- **Real counterpoint:** independent voices checked against the voice-leading rules Bach followed.
- **An ending:** a return home, a final entry and a cadence.

Each piece comes out as MIDI, audio and a readable plan of its form.

## Listen

Click a picture to open the video with sound. **Bright notes** are entries of the subject;
**dim notes** are everything written around them. Each voice has its own colour.

<table>
<tr>
<td width="50%" valign="top">
<a href="docs/media/fugue-a-flat-major.mp4"><img src="docs/media/fugue-a-flat-major.gif" alt="Fugue in A-flat major"></a>
<br><b>Fugue in A-flat major</b> · 4 voices · 51 bars
<br>Subject from Bach's BWV 886
<br><a href="docs/media/fugue-a-flat-major.mp4">▶ Listen (3:10)</a>
</td>
<td width="50%" valign="top">
<a href="docs/media/fugue-c-minor.mp4"><img src="docs/media/fugue-c-minor.gif" alt="Fugue in C minor"></a>
<br><b>Fugue in C minor</b> · 3 voices · 40 bars
<br>Subject from Bach's BWV 847, also heard upside down
<br><a href="docs/media/fugue-c-minor.mp4">▶ Listen (2:10)</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/media/fugue-van-noordt.mp4"><img src="docs/media/fugue-van-noordt.gif" alt="Fugue in A minor on a subject by van Noordt"></a>
<br><b>Fugue in A minor</b> · 4 voices · 61 bars
<br>Subject by Anthoni van Noordt
<br><a href="docs/media/fugue-van-noordt.mp4">▶ Listen (2:58)</a>
</td>
<td width="50%" valign="top">
<a href="docs/media/fugue-a-minor.mp4"><img src="docs/media/fugue-a-minor.gif" alt="Fugue in A minor on the BWV 543 subject"></a>
<br><b>Fugue in A minor</b> · 4 voices · 78 bars
<br>Subject from Bach's BWV 543
<br><a href="docs/media/fugue-a-minor.mp4">▶ Listen (2:51)</a>
</td>
</tr>
</table>

> **What is Bach's and what isn't:** only the subject is taken from an existing piece. All four
> source fugues were held out of training. The planner places the subject and works its fragments
> into the episodes; the model writes the free counterpoint.

## How it works

```mermaid
flowchart LR
    S([Subject]) --> F[Form planner<br/><i>entries, keys, episodes</i>]
    F --> H[Harmony planner<br/><i>a chord for every unit</i>]
    H --> N[Transformer<br/><i>writes the notes</i>]
    N --> R[Rule-aware sampler<br/><i>8 candidates per bar</i>]
    R --> A[Repair and audit]
    A --> O([MIDI, audio, plan])
    R -. next bar .-> N
```

| Stage | What it decides |
| --- | --- |
| **Form planner** | The shape of the piece: voice order, tonal answers, keys, sequences, stretto, pedals, climax and coda. Rules whose probabilities come from studying Bach. |
| **Harmony planner** | The chords, from a hidden Markov model fitted on 958 pieces, constrained by the subject entries and cadences. |
| **Note model** | The notes: a 10-layer decoder-only transformer that sees the plan at every sixteenth-note step of every voice. |
| **Sampler** | Which notes are allowed: forbidden voice leading is masked, and the best of 8 candidates is kept at each barline. |
| **Repair and audit** | Any remaining forbidden breaks are fixed where possible, then counted and reported. |

## How good is it?

Measured on the 40 fugues of the current set (10 held-out subjects, 4 fugues each):

- **Rule breaks:** 1 break of a forbidden voice-leading rule across all 40 fugues, and none in the
  four above. Parallel fifths and octaves are among the rules checked.
- **Not a copy:** in the four above, the longest run of intervals and rhythms the model shares with
  any training piece is 9 to 12. For Bach's own held-out fugues, the median is 14.
- **Still short of Bach:** free lines wander more than his (65% stepwise motion, against 71%), there
  are fewer suspensions, and some episodes lack direction.

## Compose your own

Write a subject as `pitch:quarter-notes` and give its key (`--tonic 2` is D, counting semitones from C):

```bash
PYTHONPATH=src .venv/bin/python -m fugue_data.generator.compose2 \
  --subject "D4:1 A4:1 F4:1/2 E4:1/4 D4:1/4 C#4:1/2 D4:1/4 E4:1/4 F4:1/2 G4:1/2 A4:1 D4:1" \
  --meter 4/4 --mode minor --tonic 2 --voices 4 --samples 2 \
  --name my_fugue --out data/review/my_fugues \
  --motives --paced --diss-rules --spin 1.5 --line-weight 0.5 --vl12 --complement 2.0 --sustain 3.0
```

Results land in `data/review/my_fugues/my_fugue/`. Composing needs a CUDA GPU and the trained model.

> [!NOTE]
> Model weights and corpus data are not in the repository. The dataset is rebuilt from pinned public
> sources (see [docs/dataset.md](docs/dataset.md)), and the note model is trained with
> `fugue_data.generator.train` and `fugue_data.generator.dpo`.

## Explore the repository

| Path | What's there |
| --- | --- |
| [`src/fugue_data/generator/`](src/fugue_data/generator) | Planners, note model, sampler and rule checker |
| [`research/bach_fugue_techniques.md`](research/bach_fugue_techniques.md) | What makes a fugue good: form, episodes, climax |
| [`research/bach_fugue_rules.md`](research/bach_fugue_rules.md) | Bach's voice-leading rules, and how strictly he keeps them |
| [`progress/generator.md`](progress/generator.md) | The generator's development log, with measurements |
| [`docs/dataset.md`](docs/dataset.md) | The dataset pipeline: acquisition, annotation, splits, tests |
| [`tools/readme_media.py`](tools/readme_media.py) | Renders the videos on this page, organ included |

## License

[GNU AGPL v3](LICENSE). Source corpora keep their own licences, listed in [`config/sources.yaml`](config/sources.yaml).
