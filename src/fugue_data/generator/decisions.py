"""Form decisions: the planner's action language, Bach's trajectories in it,
the state text a decision model reads, and decisions -> `form` for realise_plan.

A fugue is a sequence of decisions, made one at a time. Each is one line:

    LENGTH 31                          planned length in bars (first decision)
    AREA III                           a new key area starts here (the first is AREA I / AREA i)
    ENTRY v=2 kind=subject             an entry in the current area; kinds:
                                         subject   the subject in the area's key
                                         answer    the subject at the area's fifth (tonicized, not a new area)
                                         inverted  the subject inverted, in the area's key
                                         stretto   overlaps the previous entry: + d=<beats> iv=<interval>
    EPISODE bars=3 seq=yes rest=1      free material; seq: sequential; rest: a voice resting at its end
    CADENCE PAC                        PAC / IAC / HC, at the current point, in the current area
    PEDAL tonic bars=2                 tonic / dominant pedal from here, under what follows
    CODA bars=2                        the end (after the final entry)

The key the note model sees as `area` changes only at AREA decisions. Answers
inside an area are tonicizations: they set the local key (`key`) to the
area's dominant for their span, nothing else.

Times are implicit: an entry starts at the next step at the subject's metric
position after the previous element; a stretto entry starts d beats after the
entry it follows; an episode lasts its bars; cadences and pedals take no time.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .encode import STEPS_PER_Q, _beat_q
from .labels import cad_key_name

ROOT = Path(__file__).resolve().parents[3]

ROMAN = {"I": (0, False), "i": (0, True), "II": (2, False), "ii": (2, True), "III": (4, False),
         "iii": (4, True), "IV": (5, False), "iv": (5, True), "V": (7, False), "v": (7, True),
         "VI": (9, False), "vi": (9, True), "VII": (11, False), "vii": (11, True)}
MINOR_ROMAN = {"III": (3, False), "VI": (8, False), "VII": (10, False), "ii": (2, True),
               "iii": (3, True), "vi": (8, True), "vii": (10, True)}
KINDS = ("subject", "answer", "inverted", "stretto")


def roman(rel: tuple[int, bool], home_minor: bool) -> str:
    """(semitones above home tonic, minor) -> numeral in the home mode."""
    d, m = rel[0] % 12, bool(rel[1])
    table = {**ROMAN, **MINOR_ROMAN} if home_minor else ROMAN
    for k, v in table.items():
        if v == (d, m) and (home_minor or k not in MINOR_ROMAN):
            if home_minor and k in ROMAN and k in MINOR_ROMAN and ROMAN[k] != v:
                continue
            return k
    return cad_key_name(d, m)


def from_roman(name: str, home_minor: bool) -> tuple[int, bool]:
    if home_minor and name in MINOR_ROMAN:
        return MINOR_ROMAN[name]
    return ROMAN[name]


def fifths_from_home(rel, home_minor: bool) -> int:
    """Distance on the circle of fifths between key signatures (0 = home or relative)."""
    d, m = rel
    sig = lambda t, mi: ((t + 3) * 7 % 12) if mi else (t * 7 % 12)
    a = (sig(d, m) - sig(0, home_minor)) % 12
    return min(a, 12 - a)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse(line: str) -> dict | None:
    """One decision line -> dict, or None if it is not one."""
    line = line.strip().splitlines()[0].strip() if line.strip() else ""
    parts = line.split()
    if not parts:
        return None
    op = parts[0].upper()
    kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
    try:
        if op == "LENGTH":
            return {"op": "LENGTH", "bars": int(parts[1])}
        if op == "AREA":
            name = parts[1]
            if name not in ROMAN:
                return None
            return {"op": "AREA", "key": name}
        if op == "ENTRY":
            kind = kv.get("kind", "subject")
            if kind not in KINDS:
                return None
            d = {"op": "ENTRY", "voice": int(kv["v"]) - 1, "kind": kind}
            if kind == "stretto":
                d["delay_beats"] = int(kv.get("d", 2))
                d["interval"] = int(kv.get("iv", 7))
            return d
        if op == "EPISODE":
            rest = kv.get("rest", "none")
            return {"op": "EPISODE", "bars": max(1, int(kv.get("bars", 2))),
                    "seq": kv.get("seq", "no") == "yes",
                    "rest": None if rest == "none" else int(rest) - 1}
        if op == "CADENCE":
            t = parts[1].upper()
            return {"op": "CADENCE", "type": t} if t in ("PAC", "IAC", "HC") else None
        if op == "PEDAL":
            deg = parts[1].lower()
            if deg not in ("tonic", "dominant"):
                return None
            return {"op": "PEDAL", "degree": 0 if deg == "tonic" else 7, "bars": max(1, int(kv.get("bars", 2)))}
        if op == "CODA":
            return {"op": "CODA", "bars": max(1, int(kv.get("bars", 2)))}
    except (KeyError, ValueError, IndexError):
        return None
    return None


def fmt(d: dict) -> str:
    op = d["op"]
    if op == "LENGTH":
        return f"LENGTH {d['bars']}"
    if op == "AREA":
        return f"AREA {d['key']}"
    if op == "ENTRY":
        s = f"ENTRY v={d['voice'] + 1} kind={d['kind']}"
        if d["kind"] == "stretto":
            s += f" d={d['delay_beats']} iv={d['interval']}"
        return s
    if op == "EPISODE":
        return (f"EPISODE bars={d['bars']} seq={'yes' if d['seq'] else 'no'} "
                f"rest={'none' if d['rest'] is None else d['rest'] + 1}")
    if op == "CADENCE":
        return f"CADENCE {d['type']}"
    if op == "PEDAL":
        return f"PEDAL {'tonic' if d['degree'] == 0 else 'dominant'} bars={d['bars']}"
    if op == "CODA":
        return f"CODA bars={d['bars']}"
    raise ValueError(op)


# --------------------------------------------------------------------------- #
# Timeline: decisions -> timed events
# --------------------------------------------------------------------------- #
class Timeline:
    """Places decisions in time and keeps the state a planner reads."""

    def __init__(self, meter, mode, nv, subject_steps, s0):
        self.meter, self.mode, self.nv = tuple(meter), mode, nv
        self.minor = mode == "minor"
        self.bar = int(4 * meter[0] / meter[1] * STEPS_PER_Q)
        self.beat = int(_beat_q(tuple(meter)) * STEPS_PER_Q)
        self.S = subject_steps
        self.off = s0 % self.bar
        self.t = s0                          # the cursor: where the next element starts
        self.first = s0
        self.length = None
        self.areas = []                      # [{start, key (rel), name, items: [...], cadence}]
        self.entries = []                    # [{voice, start, end, kind, key, area, ...}]
        self.episodes, self.cadences, self.pedals = [], [], []
        self.decisions = []
        self.done = False
        self.coda = None
        self.rails = False                   # inference-only rails (not applied to Bach)

    # the exposition: every voice enters once, alternating subject and answer,
    # in the home key; a voice is silent until its entry
    @property
    def entered(self):
        out = []
        for e in self.entries:
            if e["voice"] not in out:
                out.append(e["voice"])
        return out

    @property
    def in_expo(self):
        return len(self.entered) < self.nv

    @property
    def codetta_max(self):
        return max(2, round(self.S / self.bar) + 1)

    def expo_kind(self):
        return "answer" if len(self.entered) % 2 else "subject"

    def next_slot(self, t):
        k = math.ceil((t - self.off) / self.bar)
        return k * self.bar + self.off

    @property
    def area(self):
        return self.areas[-1] if self.areas else None

    def sounding_entry(self, t):
        return [e for e in self.entries if e["start"] <= t < e["end"]]

    def legal(self, d: dict, stretto_ok: bool = True) -> str | None:
        """None if the decision can follow, else why not."""
        op = d["op"]
        if self.done:
            return "the piece has ended"
        if not self.decisions:
            return None if op == "LENGTH" else "the first decision is LENGTH"
        if op == "LENGTH":
            return "LENGTH was already decided"
        if len(self.decisions) == 1 and op != "AREA":
            return "the second decision is the home AREA"
        if len(self.decisions) == 1 and from_roman(d["key"], self.minor) != (0, self.minor):
            return "the piece starts in the home key"
        if self.in_expo and self.entries:
            if op == "AREA":
                return "the exposition stays in the home key until every voice has entered"
            if op == "ENTRY" and d["voice"] in self.entered:
                return "in the exposition each voice enters once (that voice has entered)"
            if op == "ENTRY" and d["kind"] != self.expo_kind():
                return f"the exposition alternates subject and answer (this entry is the {self.expo_kind()})"
            if op == "EPISODE" and d["bars"] > self.codetta_max:
                return f"only a short codetta (at most {self.codetta_max} bars) inside the exposition"
            if op in ("PEDAL", "CODA"):
                return "not inside the exposition"
        if op == "AREA":
            if self.area and self.area["key"] == from_roman(d["key"], self.minor):
                return "already in that area"
            if self.area and not self.area["items"]:
                return "the current area is empty"
            return None
        if op == "ENTRY":
            if not 0 <= d["voice"] < self.nv:
                return "no such voice"
            if d["kind"] == "stretto":
                if not stretto_ok:
                    return "the subject admits no stretto"
                if not self.entries:
                    return "a stretto needs an entry to follow"
                lead = self.entries[-1]
                if lead["voice"] == d["voice"]:
                    return "the stretto must be in another voice"
                st = lead["start"] + d["delay_beats"] * self.beat
                if st >= lead["end"] or d["delay_beats"] < 1:
                    return "a stretto must start inside the previous entry"
                return None
            start = self.next_slot(self.t)
            if self.rails and not self.in_expo:
                why = self.saturation_rail()
                if why:
                    return why
            if any(e["voice"] == d["voice"] and e["end"] > start for e in self.entries):
                return "that voice is still playing an entry"
            if not self.entries and d["kind"] != "subject":
                return "the first entry is the subject"
            return None
        if op == "EPISODE":
            if not self.entries:
                return "an episode needs an entry before it"
            if d["rest"] is not None and not 0 <= d["rest"] < self.nv:
                return "no such voice"
            return None
        if op == "CADENCE":
            if not self.entries:
                return "nothing to cadence yet"
            if self.area["cadence"] is not None and self.area["cadence_t"] == self.t:
                return "a cadence is already here"
            return None
        if op == "PEDAL":
            return None if self.entries else "a pedal needs an entry before it"
        if op == "CODA":
            if not self.entries or self.area["key"] != (0, self.minor):
                return "the coda follows a final entry in the home key"
            if not any(k == "entry" for k, _ in self.area["items"]):
                return "the coda follows a final entry in the home key (none in this area yet)"
            if self.length and self.t < 0.75 * self.length * self.bar:
                return "too early to end (before 75% of the planned length)"
            if self.entries[-1]["kind"] == "inverted":
                return None
            return None
        return "unknown decision"

    def apply(self, d: dict):
        op = d["op"]
        self.decisions.append(d)
        if op == "LENGTH":
            self.length = d["bars"]
        elif op == "AREA":
            key = from_roman(d["key"], self.minor)
            self.areas.append({"start": self.t, "key": key, "name": d["key"], "items": [],
                               "cadence": None, "cadence_t": None})
        elif op == "ENTRY":
            if d["kind"] == "stretto":
                lead = self.entries[-1]
                start = lead["start"] + d["delay_beats"] * self.beat
            else:
                start = self.next_slot(self.t)
            expo = self.in_expo and d["voice"] not in self.entered
            e = {"voice": d["voice"], "start": start, "end": start + self.S, "kind": d["kind"], "expo": expo,
                 "area_key": self.area["key"], **({"delay_beats": d["delay_beats"], "interval": d["interval"]}
                                                 if d["kind"] == "stretto" else {})}
            self.entries.append(e)
            self.area["items"].append(("entry", e))
            self.t = max(self.t, start + self.S)
        elif op == "EPISODE":
            ep = {"start": self.t, "end": self.t + d["bars"] * self.bar, "seq": d["seq"], "rest": d["rest"],
                  "key": self.area["key"]}
            self.episodes.append(ep)
            self.area["items"].append(("episode", ep))
            self.t = ep["end"]
        elif op == "CADENCE":
            c = {"step": self._cad_step(), "type": d["type"], "key": self.area["key"]}
            self.cadences.append(c)
            self.area["items"].append(("cadence", c))
            self.area["cadence"], self.area["cadence_t"] = d["type"], self.t
        elif op == "PEDAL":
            q = {"start": self.t, "end": self.t + d["bars"] * self.bar, "degree": d["degree"]}
            self.pedals.append(q)
            self.area["items"].append(("pedal", q))
        elif op == "CODA":
            self.coda = d["bars"]
            self.done = True

    def _cad_step(self):
        """A cadence lands on the strong beat at or after the cursor (where the
        next entry overlaps it)."""
        t = self.t
        return t + (-t) % self.beat

    # ---------------------------------------------------------------- state
    def state_text(self, heard: str | None = None) -> str:
        """What the decision model reads before each decision."""
        bar = self.bar
        b = lambda s: s / bar + 1
        home = "i" if self.minor else "I"
        lines = [f"Fugue in {self.nv} voices, {self.mode}, meter {self.meter[0]}/{self.meter[1]}; "
                 f"subject {self.S / bar:.2g} bars long, entering on beat {self.off // self.beat + 1}."]
        if self.length:
            lines.append(f"Planned length: {self.length} bars. Now at bar {b(self.t):.1f} "
                         f"({100 * (self.t / bar) / self.length:.0f}% through).")
        if self.areas:
            lines.append("Key areas so far (the last is the current one):")
            far = 0
            for i, a in enumerate(self.areas):
                end = self.areas[i + 1]["start"] if i + 1 < len(self.areas) else self.t
                ents = [x for k, x in a["items"] if k == "entry"]
                eps = [x for k, x in a["items"] if k == "episode"]
                far = max(far, fifths_from_home(a["key"], self.minor))
                desc = (f"  {i + 1}. {a['name']}: bars {b(a['start']):.1f}-{b(end):.1f} ({(end - a['start']) / bar:.1f} bars), "
                        f"{len(ents)} entries, {len(eps)} episodes, "
                        f"cadence {a['cadence'] or 'none'}")
                lines.append(desc)
            a = self.area
            lines.append(f"Current area {a['name']}: {fifths_from_home(a['key'], self.minor)} fifths from home {home}; "
                         f"farthest so far {far}; {(self.t - a['start']) / bar:.1f} bars in this area.")
            lines.append("Elements in the current area so far:")
            if not a["items"]:
                lines.append("  (none)")
            for k, x in a["items"]:
                if k == "entry":
                    extra = f" d={x['delay_beats']} iv={x['interval']}" if x["kind"] == "stretto" else ""
                    lines.append(f"  entry v{x['voice'] + 1} {x['kind']}{extra}, bars {b(x['start']):.1f}-{b(x['end']):.1f}")
                elif k == "episode":
                    rest = "" if x["rest"] is None else f", v{x['rest'] + 1} rests"
                    lines.append(f"  episode {(x['end'] - x['start']) // bar} bars"
                                 f"{', sequential' if x['seq'] else ''}{rest}")
                elif k == "cadence":
                    lines.append(f"  cadence {x['type']} at bar {b(x['step']):.1f}")
                elif k == "pedal":
                    lines.append(f"  {'tonic' if x['degree'] == 0 else 'dominant'} pedal {(x['end'] - x['start']) // bar} bars")
            used = {}
            for e in self.entries:
                used[e["voice"]] = used.get(e["voice"], 0) + 1
            last = self.entries[-1]["voice"] + 1 if self.entries else None
            lines.append("Entries per voice: " + ", ".join(f"v{v + 1} {used.get(v, 0)}" for v in range(self.nv))
                         + (f"; last entry in v{last}" if last else "")
                         + f"; strettos so far {sum(e['kind'] == 'stretto' for e in self.entries)}.")
            lines.extend(self.memory_lines())
        if heard:
            lines.append(heard)
        lines.append("Next decision?")
        return "\n".join(lines)

    def saturation_rail(self) -> str | None:
        """Bach's middle sections breathe: the subject sounds ~45% of the time
        after the exposition (median; rarely above 65%), and entries come in
        groups of one to three, separated by episodes."""
        ex = [e for e in self.entries if e.get("expo")]
        x_end = max(e["end"] for e in ex)
        run = 0
        for k, x in reversed([it for a in self.areas for it in a["items"]]):
            if k == "episode":
                break
            if k == "entry" and not x.get("expo") and x["kind"] != "stretto":
                run += 1
        if run >= 3:
            return "rail: three entries since the last episode; an episode first"
        span = self.t - x_end
        if span >= 4 * self.bar:
            cov = np.zeros(span, dtype=bool)
            for e in self.entries:
                if not e.get("expo"):
                    cov[max(0, e["start"] - x_end):max(0, e["end"] - x_end)] = True
            last = max((e["end"] for e in self.entries), default=0)
            if cov.mean() > 0.6 and self.t - last < self.bar:
                return f"rail: the subject has sounded {100 * cov.mean():.0f}% of the time since the exposition; an episode first"
        return None

    def form_so_far(self) -> str:
        """The whole piece so far in one line: E = exposition entry, S/A/I/X =
        subject / answer / inverted / stretto, ep<n> = episode of n bars,
        | = a new key area, cad = cadence."""
        toks, n_e = [], 0
        for i, a in enumerate(self.areas):
            if i:
                toks.append(f"| {a['name']}:")
            else:
                toks.append(f"{a['name']}:")
            for k, x in a["items"]:
                if k == "entry":
                    n_e += 1
                    toks.append("E" if x.get("expo") else {"subject": "S", "answer": "A", "inverted": "I",
                                                            "stretto": "X"}[x["kind"]])
                elif k == "episode":
                    toks.append(f"ep{(x['end'] - x['start']) // self.bar}")
                elif k == "cadence":
                    toks.append(f"cad{x['type']}")
                elif k == "pedal":
                    toks.append("ped")
        return " ".join(toks)

    def memory_lines(self) -> list[str]:
        """Large-scale memory: the exposition, the form so far, how saturated
        with the subject the music after the exposition has been."""
        bar = self.bar
        b = lambda s: s / bar + 1
        out = []
        ent = self.entered
        if self.in_expo:
            done = ", ".join(f"v{e['voice'] + 1} {e['kind']}" for e in self.entries if e.get("expo"))
            todo = ", ".join(f"v{v + 1}" for v in range(self.nv) if v not in ent)
            out.append(f"Exposition in progress: entered {done or 'none'}; still silent until their entry: {todo}; "
                       f"the next entry is the {self.expo_kind()}.")
            return out
        ex = [e for e in self.entries if e.get("expo")]
        x_end = max(e["end"] for e in ex)
        out.append(f"Exposition: bars {b(ex[0]['start']):.1f}-{b(x_end):.1f}, order "
                   + " ".join(f"v{e['voice'] + 1}" for e in ex) + ".")
        out.append("Form so far: " + self.form_so_far())
        span = self.t - x_end
        if span > 0:
            cov = np.zeros(span, dtype=bool)
            mid = [e for e in self.entries if not e.get("expo")]
            for e in mid:
                cov[max(0, e["start"] - x_end):max(0, e["end"] - x_end)] = True
            last = max((e["end"] for e in mid), default=x_end)
            eps = [e for e in self.episodes if e["start"] >= x_end]
            out.append(f"Since the exposition ({span / bar:.1f} bars): {len(mid)} entries, the subject sounding in "
                       f"{100 * cov.mean():.0f}% of the time, episodes {sum(e['end'] - e['start'] for e in eps) / bar:.0f} bars; "
                       f"the last entry ended {(self.t - last) / bar:.1f} bars ago; "
                       f"inversions {sum(e['kind'] == 'inverted' for e in self.entries)}.")
        return out

    # ---------------------------------------------------------------- form
    def to_form(self, subject_steps, tonic, rng, stretto_opts=None, extra=None) -> dict:
        """The `form` dict realise_plan takes (entries, sections, cadences, pedals)."""
        bar, beat, nv = self.bar, self.beat, self.nv
        minor = self.minor
        home = (0, minor)
        entries = []
        n_expo = 0
        seen = set()
        for i, e in enumerate(self.entries):
            expo = bool(e.get("expo")) and e["kind"] != "stretto"
            if expo:
                seen.add(e["voice"])
                n_expo += 1
            kind = e["kind"]
            key = e["area_key"]
            ent = {"voice": e["voice"], "start": e["start"], "kind": kind, "key": key, "section": "x"}
            if kind == "answer" and not expo:
                ent["kind"] = "answer"
            if expo:
                ent["section"] = "exposition"
                ent["kind"] = "answer" if n_expo % 2 == 0 else "subject"
            if kind == "stretto":
                opts = stretto_opts or []
                if not opts or i == 0:
                    ent["kind"] = "subject"
                    ent["start"] = max(e["start"], entries[-1]["start"] + subject_steps if entries else e["start"])
                else:
                    want = (e["delay_beats"] * beat, e["interval"])
                    lead_i = len(entries) - 1
                    up = e["voice"] < entries[lead_i]["voice"]          # follower above the leader
                    dl, iv = min(opts, key=lambda o: (abs(o[0] - want[0]) / beat + (0 if o[1] == want[1] else 1.5)
                                                      + (0 if (o[1] > 0) == up else 4)))
                    ent.update({"start": entries[lead_i]["start"] + dl, "interval": iv, "leader": lead_i})
            entries.append(ent)
        # the final entry: the last entry in the home key area
        for ent in reversed(entries):
            if ent["key"] == home and ent["kind"] in ("subject", "inverted", "answer") and ent["section"] != "exposition":
                ent["section"] = "final"
                if ent["kind"] == "answer":
                    ent["kind"] = "subject"
                break
        g = 0
        for ent in entries:
            if ent["section"] == "x":
                ent["section"] = f"group{g}"
        # sections: exposition, entry spans per area, episodes, coda
        last_end = max(e["start"] + subject_steps for e in entries)
        n = self.next_bar(last_end + (self.coda or 2) * bar)
        sections = []
        expo_end = max([e["start"] + subject_steps for e in entries if e["section"] == "exposition"] or [entries[0]["start"] + subject_steps])
        sections.append({"type": "exposition", "start": 0, "end": expo_end})
        for ep in self.episodes:
            sections.append({"type": "episode", "start": ep["start"], "end": ep["end"], "to_key": ep["key"],
                             "rest_voice": ep["rest"], **({"sequence": rng.choice(["fifths", "fifths", "rising56", "falling63"])}
                                                         if ep["seq"] and ep["end"] - ep["start"] >= 2 * bar else {})})
        for a_i, a in enumerate(self.areas):
            a_end = self.areas[a_i + 1]["start"] if a_i + 1 < len(self.areas) else last_end
            es = [e for e in entries if a["start"] <= e["start"] < a_end and e["section"] != "exposition"]
            if es:
                sections.append({"type": "entries", "start": min(e["start"] for e in es),
                                 "end": max(e["start"] + subject_steps for e in es), "key": a["key"],
                                 **({"final": True} if any(e["section"] == "final" for e in es) else {})})
        sections.append({"type": "coda", "start": last_end, "end": n})
        sections.sort(key=lambda s: (s["start"], s["type"] != "exposition"))
        cads = [{"step": c["step"], "type": c["type"], "key": c["key"]} for c in self.cadences
                if c["step"] < n - bar]
        cads.append({"step": n - beat, "type": "final", "key": home, "picardy": bool(extra and extra.get("picardy"))})
        # pedals end before the final bar (the final chord's bass is the tonic);
        # a dominant pedal belongs before the final entry, not after it
        final_start = max((e["start"] for e in entries if e["section"] == "final"), default=n)
        pedals = []
        for q in self.pedals:
            q = dict(q)
            q["end"] = min(q["end"], n - bar)
            if q["degree"] == 7 and q["start"] >= final_start:
                continue
            if q["end"] - q["start"] >= bar:
                pedals.append(q)
        areas = [(a["start"] if i else 0, a["key"]) for i, a in enumerate(self.areas)]
        form = {"meter": list(self.meter), "mode": self.mode, "tonic": tonic, "nv": nv, "n_steps": n,
                "bar": bar, "beat": beat, "subject_steps": subject_steps,
                "order": [e["voice"] for e in entries if e["section"] == "exposition"],
                "entries": entries, "sections": sections, "cadences": cads, "pedals": pedals,
                "keys": [a["key"] for a in self.areas[1:]], "stretto_options": (stretto_opts or [])[:8],
                "areas": areas, "planned_length": self.length,
                "decisions": [fmt(d) for d in self.decisions]}
        form.update(extra or {})
        return form

    def episodes_before(self, e, n_seen):
        """An exposition ends at the first episode longer than a codetta (2 bars)
        after at least two entries."""
        return any(ep["end"] <= e["start"] and ep["end"] - ep["start"] > 2 * self.bar for ep in self.episodes) and n_seen >= 2

    def next_bar(self, t):
        return -(-t // self.bar) * self.bar


# --------------------------------------------------------------------------- #
# Bach's trajectories
# --------------------------------------------------------------------------- #
def bach_trajectory(lab: dict, areas: list[int], mode: str) -> dict | None:
    """Decisions of one labelled fugue. areas: per-bar key index (keyareas)."""
    from .keyareas import KEYS
    bar, n = lab["bar_steps"], lab["n_steps"]
    meter = tuple(lab["meter"])
    beat = int(_beat_q(meter) * STEPS_PER_Q)
    tonic = lab["tonic"]
    minor = mode == "minor"
    ents = sorted([e for e in lab["entries"] if e["complete"]], key=lambda e: e["start"])
    if len(ents) < 3:
        return None
    nv = len(lab["texture"][0]) if lab["texture"] else max(e["voice"] for e in ents) + 1
    # the exposition: the first entry of each voice; a label where a voice
    # repeats before all have entered (a missed entry, or a free entry) is
    # not used (its exposition would teach the wrong thing)
    seen = []
    for e in ents:
        if len(seen) == nv:
            break
        if e["voice"] in seen:
            return None
        seen.append(e["voice"])
    if len(seen) < nv:
        return None
    expo_ids = {id(e) for e in ents[:nv]}
    expo_end = max(e["end"] for e in ents[:nv])
    S = int(np.median([e["end"] - e["start"] for e in ents]))
    s0 = ents[0]["start"]
    rel = lambda k: ((KEYS[k][0] - tonic) % 12, bool(KEYS[k][1]))
    # area boundaries (bars) -> steps; snap a boundary that falls inside an
    # entry to that entry's start (the planner's AREA comes before the entry)
    # the exposition is in the home key: the answers' dominant colour is a
    # tonicization, not an area
    areas = list(areas)
    for b in range(min(len(areas), -(-expo_end // bar))):
        areas[b] = areas[0]
    bounds = [(0, rel(areas[0]))]
    for b in range(1, len(areas)):
        if areas[b] != areas[b - 1]:
            st = b * bar
            for e in ents:
                if e["start"] < st < e["end"] and st - e["start"] <= (e["end"] - e["start"]) // 2:
                    st = e["start"]
            bounds.append((st, rel(areas[b])))
    tex = np.array(lab["texture"]) if lab["texture"] else None
    events = []                                   # (time, order, decision)
    for st, k in bounds:
        events.append((st, 0, {"op": "AREA", "key": roman(k, minor)}))
    seqs = lab.get("sequences") or []
    ends = []
    prev_end = None
    for i, e in enumerate(ents):
        kind = "subject"
        area_here = [k for st, k in bounds if st <= e["start"]][-1]
        lvl = (e["transpose"] - area_here[0]) % 12
        if id(e) in expo_ids:
            kind = "answer" if i % 2 else "subject"
        elif prev_end is not None and e["start"] < prev_end - beat:
            kind = "stretto"
        elif e.get("transformations") and any("inv" in str(t).lower() for t in e["transformations"]):
            kind = "inverted"
        elif lvl == 7 and i > 0:
            kind = "answer"
        d = {"op": "ENTRY", "voice": e["voice"], "kind": kind, "_e": e}
        if kind == "stretto":
            lead = ents[i - 1]
            d["delay_beats"] = max(1, int(round((e["start"] - lead["start"]) / beat)))
            diff = e["transpose"] - lead["transpose"]
            if diff % 12 == 0:
                diff = 12 if e["voice"] < lead["voice"] else -12
            opts = (12, -12, 7, -5, 5, -7)
            d["interval"] = min(opts, key=lambda o: (abs(o - diff) if (o - diff) % 12 == 0 else 99, abs(o - diff)))
        events.append((e["start"], 2, d))
        prev_end = max(prev_end or 0, e["end"])
    # episodes: gaps of at least a bar between entry coverage
    cov = np.zeros(n, dtype=bool)
    for e in ents:
        cov[e["start"]:e["end"]] = True
    last_end = max(e["end"] for e in ents)
    s = s0
    while s < last_end:
        if cov[s]:
            s += 1
            continue
        e_ = s
        while e_ < last_end and not cov[e_]:
            e_ += 1
        if e_ - s >= bar // 2:
            nxt = next((x for x in ents if x["start"] >= e_), None)
            rest = None
            if tex is not None and nxt is not None:
                lb = max(0, e_ // bar - 1)
                if lb < len(tex) and tex[lb][nxt["voice"]] == 0:
                    rest = nxt["voice"]
            # an area boundary inside the episode splits it: the episode
            # modulates (EPISODE, AREA, EPISODE); pieces under a bar join a neighbour
            cuts = [b for b, _ in bounds[1:] if s + bar <= b <= e_ - bar]
            edges = [s] + cuts + [e_]
            for j in range(len(edges) - 1):
                a_, b_ = edges[j], edges[j + 1]
                events.append((a_, 1, {"op": "EPISODE", "bars": max(1, int(round((b_ - a_) / bar))),
                                       "seq": any(a_ <= q["start"] < b_ for q in seqs),
                                       "rest": rest if j == len(edges) - 2 else None, "_end": b_}))
        s = e_
    # cadences near a structural point (an entry start or an area boundary, +-1 bar)
    marks = [e["start"] for e in ents] + [b for b, _ in bounds[1:]]
    for c in lab["cadences"]:
        if c["type"] in ("PAC", "IAC", "HC") and any(abs(c["step"] - m) <= bar for m in marks) and c["step"] < last_end:
            events.append((c["step"] - bar // 4, 1.5, {"op": "CADENCE", "type": c["type"]}))
    for q in lab.get("pedals") or []:
        deg = str(q["degree"])
        if deg in ("I", "V", "local I", "local V"):
            events.append((q["start"], 1.2, {"op": "PEDAL", "degree": 0 if deg.endswith("I") and not deg.endswith("V") else 7,
                                             "bars": max(1, int(round((q["end"] - q["start"]) / bar)))}))
    events.sort(key=lambda x: (x[0], x[1]))
    # in a fugue the final area must be home; drop AREA events after the last entry
    decisions = [{"op": "LENGTH", "bars": int(round(n / bar))}]
    seen_area = False
    for t, o, d in events:
        if d["op"] == "AREA" and t >= last_end:
            continue
        if d["op"] == "AREA" and not seen_area:
            d = {"op": "AREA", "key": "i" if minor else "I"}
            seen_area = True
        decisions.append(d)
    # transient areas (nothing decided inside them) fold into the next one;
    # an AREA naming the area already in force is dropped
    clean = []
    for d in decisions:
        if d["op"] == "AREA" and clean:
            j = len(clean) - 1
            while j >= 0 and clean[j]["op"] in ("CADENCE", "PEDAL"):
                j -= 1
            if clean[j]["op"] == "AREA" and len(clean) > 2:
                clean[j] = d
                continue
            cur = next((x["key"] for x in reversed(clean) if x["op"] == "AREA"), None)
            if cur == d["key"]:
                continue
        clean.append(d)
    decisions = clean
    # the final home area starts before the final entry group: an AREA that
    # the segmenter put after the last entry moves to before that group
    home = "i" if minor else "I"
    last_e = max(i for i, d in enumerate(decisions) if d["op"] == "ENTRY")
    cur = next((d["key"] for d in reversed(decisions[:last_e]) if d["op"] == "AREA"), None)
    if cur != home:
        decisions = [d for i, d in enumerate(decisions) if not (i > last_e and d["op"] == "AREA")]
        j = last_e
        while j > 0 and decisions[j]["op"] == "ENTRY" and decisions[j]["kind"] == "stretto":
            j -= 1
        k = j - 1
        while k > 0 and decisions[k]["op"] in ("CADENCE", "PEDAL"):
            k -= 1
        if decisions[k]["op"] == "AREA":
            decisions[k] = {"op": "AREA", "key": home}          # it held nothing: replace it
        else:
            decisions.insert(j, {"op": "AREA", "key": home})
    coda = max(1, int(round((n - last_end) / bar)))
    # the last area must be home for the coda: append one before the final entry if not
    decisions.append({"op": "CODA", "bars": coda})
    return {"piece_id": lab["piece_id"], "meter": list(meter), "mode": mode, "nv": nv, "tonic": tonic,
            "subject_steps": S, "s0": s0, "bar": bar, "decisions": decisions}


def replay(traj: dict, check: bool = True, fix_time: bool = True):
    """Run a trajectory through a Timeline: [(state_text, decision_line)] for
    training, dropping decisions the timeline refuses (counted)."""
    tl = Timeline(traj["meter"], traj["mode"], traj["nv"], traj["subject_steps"], traj["s0"])
    out, refused = [], []
    for d in traj["decisions"]:
        if d["op"] == "EPISODE" and "_end" in d and fix_time:
            # the episode ends where Bach's does, wherever the timeline is
            d = {**d, "bars": max(1, int(round((d["_end"] - tl.t) / tl.bar)))}
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        why = tl.legal(d) if check else None
        if why and (why.startswith("too early") or why.startswith("rail:")):
            why = None                         # an inference rail; Bach may end with a long coda
        if why:
            # repairs a trajectory's small inconsistencies with the timeline's model
            if d["op"] == "CODA" and "home" in why:
                fix = {"op": "AREA", "key": "i" if tl.minor else "I"}
                if not tl.legal(fix):
                    out.append((tl.state_text(), fmt(fix)))
                    tl.apply(fix)
                    why = tl.legal(d)
            if why:
                refused.append((fmt(d), why))
                continue
        out.append((tl.state_text(), fmt(d)))
        tl.apply(d)
    return out, refused, tl


def load_trajectories(split: str | tuple = ("train",)) -> list[dict]:
    """Bach's trajectories for labelled fugues of the given split(s)."""
    from .encode import load_corpus
    from .keyareas import piece_areas
    from .labels import notes_from_grid
    splits = (split,) if isinstance(split, str) else split
    labs = {}
    for f in (ROOT / "data" / "labels").glob("*.json"):
        lab = json.loads(f.read_text())
        if lab.get("sections") and lab.get("entries"):
            labs[lab["piece_id"]] = lab
    out = []
    for p in load_corpus(ROOT, baroque=True, detect_entries=False):
        lab = labs.get(p["piece_id"])
        if lab is None or p["split"] not in splits:
            continue
        ar = piece_areas(notes_from_grid(p["grid"]), p["n_steps"], lab["bar_steps"], p["tonic"],
                         p["mode"] == "minor", cadences=lab["cadences"])
        tr = bach_trajectory(lab, ar, p["mode"])
        if tr:
            tr["split"] = p["split"]
            out.append(tr)
    return out


if __name__ == "__main__":
    import sys
    trs = load_trajectories(("train", "validation", "test"))
    n_ref = 0
    for tr in trs[: int(sys.argv[1]) if len(sys.argv) > 1 else 3]:
        pairs, refused, tl = replay(tr)
        print("=" * 80, tr["piece_id"], tr["split"], f"{len(pairs)} decisions, refused {refused}")
        for s, d in pairs:
            print(d)
        print(pairs[len(pairs) // 2][0])
    tot = [replay(t) for t in trs]
    print(len(trs), "trajectories;", sum(len(p) for p, _, _ in tot), "decisions;",
          sum(len(r) for _, r, _ in tot), "refused")
