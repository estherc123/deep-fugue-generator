"""Add piano-roll note data to rating pairs made before rate_pairs wrote it."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.rate_pairs import note_list, LEAD_BARS
from fugue_data.generator.form_planner import plan_piece, subject_from_piece
from fugue_data.generator.sample import plan_tokens
from fugue_data.generator.encode import STEPS_PER_Q
from fugue_data.review.export_audio import QUARTER_SECONDS
import fcntl
out = Path("data/review/rating")
listing = out / "site" / "pairs.json"
subj, plans = {}, {}
with open(out / "site" / ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    pairs = json.loads(listing.read_text())
    for q in pairs:
        if "notes" in q:
            continue
        z = np.load(out / "pairs" / f"{q['id']}.npz")
        meta = json.loads(str(z["meta"]))
        pid, seed = meta["subject_from"], int(meta["seed"])
        key = (pid, seed)
        if key not in plans:
            if pid not in subj:
                subj[pid] = subject_from_piece(pid)
            s, meter, mode, tonic, nv = subj[pid]
            p = plan_piece(s, meter, mode, tonic, nv, seed=seed, piece_id=meta["name"], groups=meta.get("groups"),
                           motives=bool(meta.get("episode_motives")), paced=bool(meta.get("paced")))
            plans[key] = (plan_tokens(p) >= 0, p["form"]["bar"])
        fixed, bar = plans[key]
        cut, stop = int(z["cut"]), int(z["stop"])
        lead = max(0, cut - LEAD_BARS * bar)
        q.update({"cutQ": (cut - lead) / STEPS_PER_Q, "lengthQ": (stop - lead) / STEPS_PER_Q, "barQ": bar / STEPS_PER_Q,
                  "quarterSeconds": QUARTER_SECONDS,
                  "notes": {sd: note_list(z[sd], lead, fixed[:stop]) for sd in ("a", "b")}})
        print(q["id"], len(q["notes"]["a"]), flush=True)
    listing.write_text(json.dumps(pairs))
