# Bach fugue form: rules and conventions for a form planner

This file covers the form of a Bach fugue: what happens where, in what order, and how much of it. It is written to feed an algorithmic planner that chooses the next form element (entry, episode, stretto, pedal, cadence), so every rule is phrased to be checkable where possible. Voice-leading detail is already in `research/bach_fugue_rules.md` and corpus rates in `research/bach_rule_rates.json`. Section 8 only summarises them.

**Strength tags**

- **STRICT**: Bach almost always does this (exceptions are a handful of named pieces).
- **TYPICAL**: most fugues, roughly 60–90%.
- **STYLISTIC**: a frequent tendency, a good default and a useful prior, but often broken.

**Number provenance.** Numbers are marked as one of:

- *(src)*: taken from a named source.
- *(ex)*: worked from a named piece, with bar numbers.
- *(est)*: my estimate from familiarity with the repertoire. Treat these as priors to fit against the corpus in `data/`, not as facts.

**Sources (short keys used inline)**

- **[Gedalge]** André Gedalge, *Traité de la fugue* (1901); Eng. tr. A. Levin, *Treatise on the Fugue* (1965). The "school fugue" (fugue d'école) model.
- **[Prout]** Ebenezer Prout, *Fugue* (1891) and *Fugal Analysis* (1892). Prout keeps stressing that Bach is freer than the school rules. See e.g. *Fugue* ch. 9 ("The Episode"), Wikisource transcription.
- **[Mann]** Alfred Mann, *The Study of Fugue* (1958). Fux, Marpurg and Albrechtsberger on fugue, plus the history of the answer.
- **[Kennan]** Kent Kennan, *Counterpoint*, 4th ed. (1999), chs. on the fugue (exposition, answer, episode, stretto, later sections).
- **[Renwick]** William Renwick, *Analyzing Fugue: A Schenkerian Approach* (1995). Tonal answer and the subject–answer junction.
- **[Bruhn]** Siglind Bruhn, *J.S. Bach's Well-Tempered Clavier: In-depth Analysis and Interpretation* (1993). Per-fugue entry counts and section maps.
- **[Ledbetter]** David Ledbetter, *Bach's Well-tempered Clavier: The 48 Preludes and Fugues* (2002). Fugue types (stile antico, dance, permutation, stretto fugue).
- **[OMT]** Mark Gotham et al., *Open Music Theory* 2e, "High Baroque Fugal Exposition". https://viva.pressbooks.pub/openmusictheory/chapter/high-baroque-fugal-exposition/ (mirror: https://human.libretexts.org/Bookshelves/Music/Music_Theory/Open_Music_Theory_2e_(Gotham_et_al.)/02%3A_Counterpoint_and_Galant_Schemas/2.09%3A_High_Baroque_Fugal_Exposition)
- **[McDonald]** K. McDonald, *Stretto in Bach's Well-Tempered Clavier* (MA thesis, Western University). Corpus study of all 48. https://ir.lib.uwo.ca/etd/6759
- **[SFCM]** San Francisco Conservatory analysis lecture, "Fugue". https://www.sfcm.edu/sites/default/files/sfcm-theory/analysis_lectures/22_fugue/fugue.pdf
- **[Altschuler]** E. Altschuler, statistical essays on the 48. Entry counts, e.g. WTC I/20 A minor: 37 entries per Altschuler vs 39 per Bruhn. The counts differ because some entries are incomplete (earsense.org WTC pages summarise both).

**Running example (used throughout): WTC I/2, C minor, 3 voices, 31 bars, subject about 2 bars** (ex):

| Bars | Event |
|---|---|
| 1–2 | S, alto, i |
| 3–4 | A, soprano, v (tonal) |
| 5–6 | Codetta (sequential, from subject head) |
| 7–8 | S, bass, i (end of exposition) |
| 9–10 | Episode 1 |
| 11–12 | S, soprano, III (Eb) |
| 13–14 | Episode 2 |
| 15–16 | S, alto, v (G minor) |
| 17–19 | Episode 3 |
| 20–21 | S, soprano, i |
| 22–25 | Episode 4 (the exposition's codetta material, inverted between voices) |
| 26–27 | S, bass, i |
| 28 | Link |
| 29–31 | S, soprano, over a tonic pedal; Picardy third; texture thickens at the last chord |

Totals: 8 statements, 16 of 31 bars containing the subject (about 52%). The episodes are 2–4 bars long, i.e. 1–2 subject lengths. There is no stretto and there are no inversions. Two regular countersubjects.

---

## 1. Exposition

### 1.1 Entry mechanics

- **EX-1 STRICT. Every voice begins its part with the subject or the answer.** Before its first entry a voice is silent. No voice plays free counterpoint, an accompaniment or a "filler" before it has stated the theme. Voices are introduced one at a time [Kennan; OMT: "one voice begins with the subject, then the next voice enters with the answer"; Gedalge].
  - **Exceptions in Bach are rare and marked.** They are:
    - continuo-accompanied vocal and instrumental fugues, where the bass continuo plays from bar 1;
    - a few organ works in which the pedal is held back to make a late, climactic entry. Here the manual voices still enter by subject, and the pedal's first notes are also the subject;
    - keyboard fugues that start with a chordal or free gesture, e.g. some toccata-fugues and the Fantasia-style openings. These are outside the 48 proper.

  In the 48 and the *Art of Fugue*, treat EX-1 as inviolable.
- **EX-2 STRICT. One new voice per entry; entries do not overlap in the exposition.** Each new voice starts when (or just after) the previous statement ends, or after a codetta. Exceptions are stretto-expositions: e.g. *Art of Fugue* Contrapunctus 5–7 and some later Contrapuncti, and WTC I/1 has very close entries. Treat these as a separate "stretto fugue" type (see 4.1).
- **EX-3 STRICT. Alternation of tonic and dominant levels.** Entry *k* is at the tonic level (Subject, S) if *k* is odd, and at the dominant level (Answer, A) if *k* is even. This gives S A S A (S). [Gedalge; Kennan; Mann on Marpurg]
  - **TYPICAL exception:** S A A S, with the two answers in adjacent voices. This occurs in 4-voice fugues, e.g. WTC I/1 C major: alto S, soprano A, tenor A, bass S (ex).
  - **Rare:** an answer at the subdominant level.
- **EX-4 TYPICAL. Voice order.** The answer enters in a voice adjacent to the subject's voice. The pattern is usually stepwise through the texture: top-down (S, A, T, B), bottom-up (B, T, A, S), or starting from an inner voice and pairing outward, e.g. A S T B or T A S B.
  - **STYLISTIC:** a new voice usually enters as the current highest or lowest sounding voice, so an inner voice rarely enters last [OMT: new voice "should be the highest or lowest at its entry"].
  - **STYLISTIC:** in organ fugues the pedal (bass) is very often last.
  - **Counts.** 3-voice fugues favour A S B or S A B. 4-voice fugues favour A S T B, T A S B, B T A S or S A T B (est).
- **EX-5 STRICT. Metric placement.** Every entry starts at the same metric position as the original subject. If the subject begins on beat 1, every entry begins on beat 1. If it begins on an upbeat, every entry begins on the corresponding upbeat [OMT: entries "always enter on metrically comparable positions"].
- **EX-6 STRICT. Register.** Each statement lies in its own voice's register. The answer is a 5th above or a 4th below the subject. The S/A octave placement follows the voice's range, not a fixed interval.

### 1.2 Real vs tonal answer

- **ANS-1 STRICT. The answer is the subject transposed to the dominant.** It is *real* (exact) unless the subject's head emphasises scale degree 5 or the subject modulates to V. In those cases it is *tonal* [OMT; Mann (historical rules); Renwick; Kennan].
- **ANS-2 STRICT (when tonal).** The rules are:
  - A ^5 near the head of the subject (first note, or a prominent early note) is answered by ^1, not ^2.
  - A ^1 at the head is answered by ^5.
  - In practice the head's ^1–^5 frame maps to ^5–^1 [OMT: "sol is not transposed up to re, but instead to do"].
  - Only the head (up to the first strong-beat tonic/dominant pivot) is mutated. After the mutation point the answer is an exact transposition.
- **ANS-3 STRICT.** If the subject modulates to V by its end, the answer modulates back to I. The mutation is placed so that the answer ends in the tonic [OMT; Renwick].
- **ANS-4 TYPICAL.** Keep the mutation minimal, usually one note and at most one interval changed [OMT: "as alike as possible"]. Rhythm is never changed.
- **ANS-5 STYLISTIC.** Among Bach's fugues, tonal answers are common. Roughly half to two-thirds of WTC subjects that begin on ^5 or touch ^5 in the head get a tonal answer (est). Planner implication: decide real vs tonal per subject by an analysis of the head, not at random.

### 1.3 Countersubject (CS) and free counterpoint

- **CS-1 TYPICAL.** When voice *n* starts the answer, the previous voice continues with a countersubject that recurs against later entries [Kennan; OMT].
  - About 60–70% of WTC fugues have at least one regular CS (est).
  - Several have two, e.g. WTC I/2 C minor and WTC I/21.
  - Some have none and use only free counterpoint, e.g. many stile-antico fugues such as WTC I/4 C# minor (5v) and WTC I/1 C major (est).
- **CS-2 TYPICAL.** The CS is invertible at the octave (it works above or below the subject) [OMT: "avoid fifths, because fifths invert to fourths"]. In a 3-voice fugue with two countersubjects, the trio S + CS1 + CS2 is triple counterpoint. All 6 vertical permutations should be usable. Bach rotates them through the fugue, e.g. WTC I/2 and WTC I/21 (Bruhn).
- **CS-3 TYPICAL.** The CS contrasts rhythmically with the subject. It moves when the subject holds and holds when the subject moves. It often uses a different note-value layer.
- **CS-4 STYLISTIC.** The CS does not accompany every later entry. It is most consistent in the exposition and early middle entries, and it is often fragmented or dropped near the end and in stretto [OMT/SFCM: "may only accompany the subject for a portion of its appearances"].
- **CS-5 STRICT.** A voice that has finished its statement never falls silent immediately in the exposition. It continues with the CS or free counterpoint until the exposition ends. Thinning comes after the exposition.

### 1.4 Codetta / link / bridge

- **COD-1 TYPICAL.** A short link is inserted between two exposition entries when it is needed to:
  1. return from the dominant to the tonic before the next subject;
  2. let the rhythm or metric position line up (EX-5);
  3. give the ear a breath.

  [OMT "links"; Kennan "codetta"; Gedalge "codetta"]. It most often comes between entry 2 (answer) and entry 3 (subject), as in WTC I/2 bars 5–6 (ex).
- **COD-2 TYPICAL.** Length is 0 to 1 subject length. It is most often ½–1 bar, and 2 bars only for short subjects (est). An exposition has 0–2 codettas. At most one between any pair of entries.
- **COD-3 STYLISTIC.** Codetta material is derived from the subject head or tail or from the CS, usually in a 1–2 step sequence. The material often returns later as episode material, e.g. WTC I/2's codetta motive returns in episodes 3–4 (ex).

### 1.5 Exposition length

- **EXL-1 TYPICAL.** The formula is `L_expo ≈ N_voices × L_subj + Σ codettas`. That is N to N+1 subject lengths. In the 48 this is typically 15–30% of the fugue's length (est). Worked case: WTC I/2, exposition bars 1–8 of 31, 26% (ex).
- **EXL-2 STYLISTIC.** The more voices, the larger the share for the exposition. 5-voice fugues can spend 30–40% before the first true middle entry (est).

### 1.6 End of the exposition, redundant entry, counter-exposition

- **EXE-1 STRICT.** The exposition ends when the last voice has completed its entry. All N voices are then sounding.
- **EXE-2 TYPICAL.** Right after the last entry comes either:
  - (a) the first episode, which is the usual case and modulates away (e.g. WTC I/2); or
  - (b) a cadence in I or V followed by an episode.
- **EXE-3 STYLISTIC.** Optional extras after the exposition:
  - A *redundant entry* [OMT], an extra (N+1)-th statement, usually in the tonic or dominant and usually in the voice that began. Frequency: perhaps 20–30% of WTC fugues (est). It is sometimes the start of a counter-exposition.
  - A *counter-exposition* [Gedalge, Prout]: a second full or partial round of entries in I and V. The S/A roles are usually swapped (voices that had S now take A) and the voice order is often different. This is more of a school-fugue and organ habit than a WTC habit. Under ~15% of the 48 have a clear one (est).
- **EXE-4 STRICT.** No modulation to a key other than V before the exposition ends, except the brief tonicisations inside codettas.

---

## 2. Middle section(s): middle entries

- **MID-1 TYPICAL. Key areas.** Middle entries visit closely related keys (within one accidental of the tonic) [Gedalge; Kennan; Prout]:
  - Major tonic: vi, IV, ii, iii (and V again). The most common first stop is vi, or V/IV.
  - Minor tonic: III (by far the most common first stop), v, iv, VI, VII.
  - In WTC I/2: III, then v, then back to i (ex).

  Gedalge's school order is relative, then subdominant group (IV and its relative), then dominant group (relative of V). Bach does not follow it rigidly [Prout].
- **MID-2 TYPICAL. Count of key areas.** A short WTC fugue (20–40 bars) visits 1–3 non-tonic key areas. Long organ fugues and Book II fugues visit 3–5 (est).
- **MID-3 TYPICAL. Grouping.** Each key area gets 1–2 entries, sometimes 3. When two entries share an area they are typically a subject/answer pair in that key (e.g. vi and iii, or the relative key and its dominant). They sit in different voices, consecutive or separated by a short link (est).
  - **STYLISTIC:** a middle-entry pair works like a "mini-exposition" in the new key.
- **MID-4 STRICT. No back-to-back statements in the same voice** outside an ostinato or pedal fugue. A voice never states the subject twice in a row with nothing between. Consecutive entries are in *different* voices.
- **MID-5 TYPICAL. Entry groups are separated by episodes.** In a non-stretto fugue the pattern after the exposition is roughly `(E, group)+`, where E is an episode and a group is 1–2 entries. Entries stated one after another without any gap (more than 2 in a row) are rare outside the exposition and stretto sections [Kennan; Prout].
  - **Spacing:** the gap from the end of one middle entry (or group) to the start of the next is typically 0.5–2 subject lengths. WTC I/2 has 2, 3, 4 and 1 bars (ex) with a 2-bar subject.
- **MID-6 TYPICAL. The tonic is avoided in the middle.** After the exposition and before the final section, entries are mostly in non-tonic keys. The first return to i/I is a structural marker, often 60–75% of the way through (est). WTC I/2 returns at bar 20 of 31, 65% (ex). Brief tonic entries in mid-piece occur but are not the norm.
- **MID-7 TYPICAL. Voice rotation.** Over the whole fugue every voice gets at least 2 statements. No voice goes much more than about 3 consecutive entries (by other voices) without its own statement (est).
  - **STYLISTIC:** the bass gets the subject relatively rarely in the middle and is "saved" for structural moments (the return, the final entry). This is especially true of the organ pedal.
- **MID-8 TYPICAL. Modulation is done by episodes, not by entries.** An entry is normally stated entirely in one key. The episode before it modulates to that key and cadences, or arrives on the new key's dominant, just before the entry begins.
- **MID-9 STYLISTIC.** Middle entries may be varied with:
  - a changed head (tonal adjustment, as in an answer);
  - a truncated tail;
  - mode change (the subject in the relative major);
  - and later in the piece, inversion or stretto (section 4).

---

## 3. Episodes

- **EP-1 STRICT (Bach).** Episode material is derived from the subject (head or tail motive), the countersubject or the codetta. Bach almost never uses unrelated free material [Prout ch. 9; Kennan; Gedalge; SFCM: "a section in which there are no voice entries"].
- **EP-2 TYPICAL. Episodes are sequential.** A 1–2 bar model is repeated 2–4 times, most often 3, by step, usually descending. Other sequence types:
  - descending 5ths (circle-of-fifths sequences, the commonest harmonic engine);
  - ascending 2nds by 5–6 (rising tension, often before a return);
  - 2-voice canonic sequences over a free 3rd voice.
- **EP-3 TYPICAL. Function.** One or more of:
  - (a) modulate to the next entry key (the most common);
  - (b) relieve texture and thematic density;
  - (c) build to a return;
  - (d) lead into a pedal or cadence.

  Most episodes end on the V of the next key or with a cadence in it [Kennan; Gedalge].
- **EP-4 TYPICAL. Length.**
  - Most episodes run 0.5–2 subject lengths.
  - Short subjects (1 bar) give episodes of 1–4 bars.
  - Long subjects (4+ bars) give episodes of 2–6 bars.
  - The longest episode is often the one before the final tonic return or the pedal (est). Organ fugues have longer episodes, up to 3–4 subject lengths, e.g. BWV 542 (G minor) and BWV 548 (E minor, "Wedge", which is even ternary with a long free middle) (est).
- **EP-5 TYPICAL. Texture.** Episodes are usually thinner than entries. In an N-voice fugue they often run with N−1 voices, sometimes 2 [Prout; Kennan]. They are the main place where a voice drops out (section 7).
- **EP-6 STYLISTIC. Recurring episodes.** An episode may return later transposed and/or with its voices exchanged by invertible counterpoint, e.g. WTC I/2 episodes 2 and 4, and WTC I/3. This is common in the 48. Planner: allow an "episode-recall(kind, transposed, voices permuted)" action.
- **EP-7 STYLISTIC. Count.** The number of episodes is about the number of entry groups after the exposition, ±1. A typical 3-voice WTC fugue has 3–5 episodes, counting the exposition codetta separately (est).
- **EP-8 STYLISTIC.** Episode share of the total length is 25–45% in "episodic" fugues and under 10% in stretto or ricercar fugues such as WTC I/1 (which has essentially no episodes) and WTC I/4 (est).

---

## 4. Stretto, inversion, augmentation, diminution

### 4.1 Stretto

- **ST-1 TYPICAL. Placement.** Stretto (a second entry starting before the first has finished) appears in the second half, especially in the final third or at the final tonic return [Gedalge (a dedicated stretto section before the pedal); Kennan].
  - McDonald's corpus test on all 48 did *not* find strong statistical support for "stretto clusters toward the end" or "entries get closer toward the end". The density hypothesis was directly contradicted [McDonald abstract].
  - So treat "later and tighter" as a planning *preference* (STYLISTIC). It is not a law. Several fugues use stretto from early on.
- **ST-2 TYPICAL. Frequency.** Roughly half of the 48 fugues contain at least one stretto (est; many sources say "about half"). It is concentrated in the stretto-type fugues:
  - WTC I/1 C major (stretto from bar 7 onward, then increasingly tight);
  - WTC I/8 D# minor (stretto, inversion, augmentation);
  - WTC I/20 A minor (inversion and stretto);
  - WTC I/22 Bb minor (5v);
  - WTC II/5 D major;
  - WTC II/9 E major (stile antico);
  - WTC II/22 Bb minor;
  - *Art of Fugue* Contrapunctus 5–7.

  Fugues with dance or gigue subjects and highly episodic fugues (e.g. WTC I/2, I/10 E minor 2v, I/21 Bb major) often have none.
- **ST-3 TYPICAL. Distance and count.**
  - The time lag between overlapping entries is typically ½ to ⅔ of the subject length for a first, looser stretto. The tightest are 1 beat to 1 bar.
  - A stretto passage has 2 to N entries.
  - A *stretto maestrale* (all voices, the subject complete in each) is rare, a climactic event in perhaps 3–6 of the 48 (est).
- **ST-4 STRICT.** Stretto entries keep EX-5 (metric comparability, adjusted to the lag) and are diatonic in the current key. They are often a mix of S and A levels, or at the octave or 5th, sometimes at other intervals (e.g. Contrapunctus 5–7). The planner must check that a stretto is contrapuntally valid for the chosen lag and interval. Only some pairs of lag and interval work for a given subject. Precompute them.
- **ST-5 STYLISTIC. Order of distances.** If there are multiple strettos, the later ones are usually tighter or have more voices than the earlier ones (Gedalge's progressive stretto). Bach often follows this in stretto fugues, but McDonald finds it not reliable corpus-wide.
- **ST-6 STYLISTIC. Partial strettos.** In practice many strettos are *partial*: the leading entry is incomplete, or only the head is imitated. Planner: allow head-only overlaps as a weaker stretto.

### 4.2 Inversion (melodic, "al rovescio")

- **INV-1 STYLISTIC.** Inverted subject entries appear in a minority of the 48, around 8–10 (est). Examples: I/6 D minor, I/8 D# minor, I/15 G major, I/20 A minor, II/3 C# major. They also appear throughout the *Art of Fugue* (Cp. 5–7 and the counter-fugues; Cp. 3 and 4 use the inverted subject as their main form).
- **INV-2 TYPICAL.** When inversion appears it is introduced in the second half, often as a section of its own: a block of inverted entries, sometimes with an "inverted exposition" in WTC I/20 and I/15. It may later be combined in stretto with the rectus (WTC I/6, I/8, Cp. 5–7).

### 4.3 Augmentation and diminution

- **AUG-1 STYLISTIC (rare).**
  - Augmentation (doubled values) occurs in only a few of the 48. Clear cases are WTC I/8 D# minor (late, with stretto) and WTC II/2 C minor (near the end).
  - It is systematic in the *Art of Fugue* (Cp. 7 *per augmentationem et diminutionem*) and in canons.
  - Placement: late (final third), often in the bass or soprano as a cantus-firmus-like climax, against normal-speed entries [Gedalge; Kennan].
- **AUG-2 STYLISTIC (rare).** Diminution (halved values) is rarer still in the 48 as a full subject statement. It appears in the *Art of Fugue* (Cp. 6, 7) and in stretto contexts. Head-motive diminution inside episodes is more common.
- **Planner prior (est):** P(any inversion) ≈ 0.2, P(augmentation) ≈ 0.05, P(diminution) ≈ 0.05. All should be gated to the region after the midpoint, and combined devices should come later than single ones.

---

## 5. Final section

- **FIN-1 STRICT. Return to the tonic.** The fugue ends in the tonic with a final subject statement in the tonic (S level, sometimes A level for the last-but-one) followed by a perfect authentic cadence [Kennan; Gedalge; Prout].
- **FIN-2 TYPICAL. Final entry voice.** The last complete statement is most often in the soprano (highest audibility) or the bass (foundation). In organ fugues the pedal is very often last. Inner-voice final statements happen but are less common (est: soprano 45%, bass 35%, inner 20%).
- **FIN-3 TYPICAL. A tonic area before the final entry.** The final section begins at the first tonic return (MID-6), about 60–80% of the way through (est). It may contain 1–3 tonic entries, stretto, and the pedal(s), separated by a short episode or link.
- **FIN-4 TYPICAL. Pedal points.** These are more common in organ fugues and Book II.
  - A dominant pedal often precedes the final entry or final stretto. It lasts 1–4 bars, or 1–2 subject lengths in organ fugues (est).
  - A tonic pedal often supports the last entry or the coda, e.g. WTC I/2 bars 29–31 (ex), I/1 (end), and many organ fugues.
  - Order when both appear: **dominant pedal before tonic pedal** (STRICT when both occur) [Gedalge; Kennan].
  - In the 48 perhaps 40–50% have an audible final tonic pedal and 20–30% a dominant pedal (est).
- **FIN-5 STYLISTIC. Climax devices near the end.**
  - Fullest texture.
  - Highest or lowest registers.
  - Stretto or combined subjects (double/triple fugues combine their subjects here, e.g. WTC II/4, BWV 552 "St. Anne", the *Art of Fugue* Cp. 8–11).
  - A dramatic pause, fermata or rhetorical rest followed by the final statement. Typical of some organ fugues and WTC I/20, II/9 style (est).
  - A deceptive cadence before the final cadence.
- **FIN-6 TYPICAL. Coda.** After the final entry there is a coda of 0.5–2 subject lengths (1–4 bars). It consists of a cadential extension over the tonic pedal, sometimes with a last allusion to the subject head [Kennan].
- **FIN-7 STYLISTIC. Final texture.** The last chord(s) often add voices beyond the nominal count to make a full cadence chord. In WTC I/2 the final chord thickens (ex). This is the one place where "extra" voices appear.
- **FIN-8 STRICT (minor-key fugues). Picardy third.** A minor fugue ends on a major tonic chord, or occasionally an open 5th or bare octave. Nearly all minor-key fugues in the 48 do this, e.g. I/2, I/4, I/16 (est: >90%).
- **FIN-9 TYPICAL. Length of the final section.** From the first tonic return to the end is about 20–35% of the total length (est). WTC I/2: bars 20–31, 39% (ex).

---

## 6. Large-scale proportions and pacing

- **PRO-1 TYPICAL. Entries vs voices.** In the 48 the total number of complete subject statements (any form) is about 2–4 × N_voices (est). Examples:
  - WTC I/2 (3v): 8 statements, 2.7×.
  - WTC I/16 G minor (4v): about 12–14 (est), about 3×.
  - Long organ fugues (4v, 100+ bars): 10–20 statements.
  - Outliers are stretto and permutation fugues. WTC I/1 (4v, 27 bars) has 22 complete plus 2 incomplete statements, about 6× [teoria.com analysis of BWV 846]. WTC I/20 (4v) has about 37–39 statements counting inversions [Bruhn; Altschuler].
- **PRO-2 TYPICAL. Entries vs length.** A planner-friendly estimate (est): `n_entries ≈ N_voices + 1 + round((L_total − L_expo) / (2.5 × L_subj))` for an episodic fugue. That means after the exposition one entry for roughly every 2–3 subject lengths of music. For a stretto fugue, raise the density about 2×.
- **PRO-3 TYPICAL. Subject saturation.** The fraction of time with at least one subject or answer sounding (complete or clearly recognisable) is:

  | Fugue type | Saturation (est) |
  |---|---|
  | Episodic fugues (I/2: 52% (ex)) | 45–65% |
  | Stretto and stile-antico fugues (I/1: about 95–100%) | 75–100% |
  | Long organ fugues with big episodes | 35–55% |

  - **Anti-saturation:** outside stretto fugues, do not exceed about 70% subject presence. Do not go more than about 2–3 subject lengths without a statement except in the longest episode (about 4 at most).
- **PRO-4 STYLISTIC. Section proportions** (episodic fugue, est):

  | Section | Share of length |
  |---|---|
  | Exposition (incl. codettas) | 20–30% |
  | Middle (entries + episodes in non-tonic keys) | 35–50% |
  | Final (tonic return → end) | 20–35% |

  The first non-tonic middle entry starts at about 25–35%. The first tonic return comes at about 60–75%.
- **PRO-5 STYLISTIC. Fugue length vs subject length.** WTC fugues are about 10–25 subject lengths long. Most WTC fugues are 25–90 bars long. Organ fugues are 15–40 subject lengths (est).
- **PRO-6 STYLISTIC. Pacing curve.** Density, harmonic tension and texture follow a broad arch with a late peak:
  1. the exposition is built up stepwise;
  2. the middle is thinner and modulating;
  3. there is a build (rising sequence, dominant pedal);
  4. the climax comes at the final tonic stretto or entry, at about 75–90%;
  5. the piece releases into the coda.

  [Kennan; Bruhn's section maps; consistent with Gedalge's school plan.]
- **PRO-7 TYPICAL. Cadential articulation.** The middle is punctuated by 2–4 clear cadences in the new keys, usually at the end of an episode and just before an entry. Interior cadences are often evaded, or overlapped by the next entry ("dovetailing") so the motion never stops [OMT "graduate the relative strength of cadences"].

---

## 7. Texture and voice count across the piece

- **TX-1 STRICT.** Texture grows by one voice per entry through the exposition: 1 → 2 → ... → N (EX-1).
- **TX-2 TYPICAL.** After the exposition, voices rest. In an N-voice keyboard fugue, middle sections spend much time with N−1 voices, especially in episodes. In 4- and 5-voice fugues, stretches of 2–3 voices are common [Prout; Kennan].
  - Prior (est), share of post-exposition time:
    - 3v fugue: 3 voices 55–70%, 2 voices 30–45%.
    - 4v fugue: 4 voices 40–60%, 3 voices 30–45%, 2 voices 5–15%.
- **TX-3 TYPICAL. Re-entry with the theme.** A voice returning after a rest of at least about 1 subject length re-enters with the subject (a middle entry), or with a clearly thematic motive (subject head, CS, episode motive). It does not re-enter with neutral filler [Kennan; Prout; Gedalge]. The rest before an entry makes the entry audible. Planner: when a middle entry is scheduled for voice v, let v rest for ≥½–1 bar before it (STYLISTIC). Conversely, a long rest by a voice should end with an entry by that voice.
- **TX-4 TYPICAL. Rest lengths.** Rests in a voice are usually ≥1 bar, or at least ½ subject length. There is no constant on/off flicker. A voice rarely drops out for more than about 25–30% of the piece in total, and the bass in organ fugues is the main exception.
- **TX-5 TYPICAL.** Full texture (all N voices) is reached at:
  - (a) the end of the exposition;
  - (b) structurally important middle entries;
  - (c) the final section (stretto, final entry, pedal).

  The last 10–15% of a fugue is almost always full texture or more (FIN-7).
- **TX-6 STRICT.** The number of real voices never exceeds N except for added chord tones at final cadences (FIN-7) and occasional chordal reinforcements in organ or toccata fugues.
- **TX-7 STYLISTIC.** Stretto passages and pedal points are full-texture. Episodes are the reduced-texture slot. Planner: tie the texture target to the section type.

---

## 8. Voice-leading and counterpoint basics (brief)

Full operational rules are in `research/bach_fugue_rules.md`. Corpus rates per 100 bars are in `research/bach_rule_rates.json`, measured over 134 fugues and 11,087 bars. In summary:

- **VL-a STRICT.** No parallel perfect 5ths or octaves/unisons between any two voices on consecutive beats, including by contrary motion. They are rare in the corpus: par8 2.4 and par5 1.5 per 100 bars, mostly in disguised or free contexts.
- **VL-b TYPICAL.**
  - Hidden/direct 5ths and octaves are avoided between the outer voices, especially with a soprano leap.
  - Dissonance is prepared and resolved (passing, neighbour, suspension, appoggiatura on the beat).
  - The leading tone in an outer voice resolves up.
  - Sevenths resolve down.
- **VL-c TYPICAL. Voice crossing** is brief (a few beats) and never puts an upper voice below the bass for long. Overlap is limited.
- **VL-d TYPICAL. Spacing.** Adjacent upper voices are within an octave. The bass may be farther away. Keyboard fugues must stay playable by two hands (span ≤ a 10th per hand).
- **VL-e TYPICAL. Independence.** Voices differ in rhythm. Avoid long homorhythm. A moving voice should be audible at every beat (the "motor" rhythm of Bach fugues).
- **VL-f TYPICAL.** Entries are not shadowed. A free voice should not double the entering subject at the unison or octave, or sit in the same register and cross it, at its entry.
- **VL-g TYPICAL. Vertical intervals on the beat.** The outer voices form 3rds/6ths (incl. 10ths/13ths) on most beats: 56% in the WTC, 72% in 2-voice texture. Unisons/octaves between them are kept for cadence arrivals (34% there, 8% elsewhere). Dissonance on the beat is mostly a prepared suspension. Full rule, Bach rates, composed-set comparison and sampler weights: VL-12 in `research/bach_fugue_rules.md`.

---

## 9. Checkable rules for a generator

Notation:

| Symbol | Meaning |
|---|---|
| N | number of voices |
| Ls | subject length (beats) |
| L | total length (beats) |
| e_i | the i-th statement (voice, start, key, form ∈ {S, A, inv, aug, dim}, complete?) |
| E | episode |
| t | normalised position in [0,1] |

Tags: S = STRICT, T = TYPICAL, Y = STYLISTIC.

1. **[S]** For each voice v: `first_onset(v) == start(first statement in v)`. No notes before a voice's first entry.
2. **[S]** The first N statements are in N distinct voices, each starting at or after the end of the previous one (non-stretto fugue), plus a codetta gap ∈ [0, 1·Ls].
3. **[S]** Exposition levels: `level(e_k) = S if k odd else A`, for k = 1..N. Allowed swap: positions 3–4 may be A,S (S A A S pattern, N=4).
4. **[S]** `metric_offset(e_i) mod bar == metric_offset(e_1) mod bar` for all statements (stretto: same beat-class as the lag allows).
5. **[S]** The answer is tonal iff the subject head contains a prominent ^5 or the subject ends in V. In a tonal answer only the head is mutated (^5→^1, ^1→^5), and the rest is an exact transposition.
6. **[T]** Each exposition voice, after its statement, keeps sounding until `t_expo_end` (CS or free counterpoint). No rests longer than 1 beat in the exposition.
7. **[T]** Codettas: count ≤ 2, each ≤ 1·Ls, located only between exposition entries. The most likely slot is between e_2 and e_3.
8. **[T]** `L_expo ∈ [N·Ls, (N+1.5)·Ls]`, and `L_expo / L ∈ [0.15, 0.35]`.
9. **[T]** Middle entry keys ⊂ closely related keys {vi, IV, ii, iii, V} (major) or {III, v, iv, VI, VII} (minor). No remote keys.
10. **[T]** Number of distinct non-tonic key areas after the exposition ∈ [1, 5]. Minor: the first area is III with p ≈ 0.6 (est). Major: the first area is vi or V with p ≈ 0.6 (est).
11. **[T]** Entries per non-tonic key area ∈ [1, 3]. A pair within one area uses different voices and is a S/A pair at that key.
12. **[S]** No voice states two consecutive statements (by order of statements) unless an ostinato or pedal fugue is declared.
13. **[T]** Between consecutive post-exposition entry groups there is an episode with `len(E) ∈ [0.5·Ls, 2·Ls]`. The longest single episode is ≤ 4·Ls (keyboard) or ≤ 5·Ls (organ).
14. **[T]** No run of more than 2 non-overlapping complete statements without an episode or link between them, outside the exposition and declared stretto sections.
15. **[T]** Each episode is ≥ 70% derived material (motives from subject, CS or codetta) and contains a sequence: a model of 1–2 bars, repeated ≥ 2 times by a constant interval.
16. **[T]** A modulation to a new key area happens inside an episode or link. Each statement lies entirely in one key.
17. **[T]** Tonic-key entries are absent in t ∈ (t_expo_end, 0.55), with at most 1 exception (a redundant entry or counter-exposition right after the exposition).
18. **[T]** First tonic return at t ∈ [0.55, 0.8]. Final tonic statement starts at t ∈ [0.8, 0.95].
19. **[S]** The last statement is in the tonic, followed by a PAC, followed by a coda of length ∈ [0, 2·Ls].
20. **[S]** Minor key: the final chord is major (Picardy) or a bare 5th/octave.
21. **[S if both]** If there is a dominant pedal and a tonic pedal, then `start(dom_pedal) < start(final statement) ≤ start(tonic_pedal)`. Pedal length ∈ [1 bar, 2·Ls] for dominant, [1 bar, 2·Ls] for tonic, and the tonic pedal reaches the final bar.
22. **[Y]** Stretto: if present, the first stretto starts at t ≥ 0.4 with p ≈ 0.8 (est). Lag ∈ [1 beat, 0.75·Ls]. Each later stretto has lag ≤ the previous one's or more voices (soft). P(stretto in fugue) ≈ 0.5.
23. **[Y]** Inversion, augmentation and diminution entries only at t ≥ 0.4. P(inv) ≈ 0.2, P(aug) ≈ 0.05, P(dim) ≈ 0.05 per fugue. Combinations (inv + stretto, aug + rectus) only after singles have appeared.
24. **[T]** Total complete statements ∈ [2·N, 4·N] for an episodic fugue (up to 6·N for a declared stretto fugue). Every voice has ≥ 2 statements.
25. **[T]** Subject saturation (fraction of beats with ≥1 statement sounding) ∈ [0.40, 0.70] for an episodic fugue, [0.70, 1.0] for a stretto fugue. Max gap between statements ≤ 4·Ls.
26. **[T]** Post-exposition texture: an N-voice fugue spends ≥ 25% of the time with fewer than N voices. Reduced texture occurs mostly in episodes. The final 10% of beats is at full N voices.
27. **[T]** A voice rest lasts ≥ max(1 bar, 0.5·Ls). A rest of ≥ 1·Ls ends with that voice entering with a statement or a thematic motive (P ≈ 0.7 for a statement (est)).
28. **[Y]** A middle-entry voice is preceded by a rest of ≥ 0.5 bar in that voice (makes the entry audible).
29. **[Y]** The bass or pedal carries ≤ 1 statement in t ∈ (t_expo_end, 0.6) and is favoured for the tonic return or final statement.
30. **[S]** No more than N real voices except added chord tones in the final 1–2 bars.
31. **[Y]** A countersubject, if one exists, accompanies ≥ 50% of the statements in t < 0.6 and may be dropped later (stretto, final).
32. **[Y]** The exposition voice order is a monotone path through registers (top-down, bottom-up, or inner-voice pair then outward). A new entering voice is the current highest or lowest.

### Planner notes

- The strongest constraints for a closed-loop planner are 1–4, 12, 16, 19–21 and 30. Treat them as hard masks on actions.
- The proportion rules (8, 13, 17–18, 22–29) are best used as soft priors or reward shaping. They are drawn from estimates (est), and the McDonald result shows that even "stretto goes at the end" is weaker than textbooks claim. Fit the priors to the repo corpus before hardening them.
- Fugue *type* switches the priors. Episodic/dance types are like WTC I/2, I/10, I/21. Stretto/stile-antico types are like I/1, I/4, II/9, AoF 5–7. A single global setting will produce average, metric-chasing output. Choose the type first, then plan.
