"""Step 5: grade every step against the answer key.

Physical picture: lay the answer key over the program's marks, photo by photo. Pair each true
torch with the program's mark for it, never using a torch or a mark twice and never pairing
things more than 3 px (300 nm) apart. Then count: how many torches were found (recall), how many
marks were real (precision), how far off the marks were (localisation error), whether each track
followed one torch (purity, identity switches) and whether its label was right (accuracy).

This is the only module that reads both the truth and the analysis output (NFR2). The analysis
modules (detect, link, classify) never import it.

Official definitions (docs/prd.md FR5 and G3, docs/architecture.md D8-D9). "Truth" means the
visible rows of the truth table.
- A found point (a detection or a track point) is matched to a true position in the same frame by
  the Hungarian algorithm, one to one, within the cut-off. Its *owner* is that true particle, or
  -1 if it has none.
- A track's owner is its most common matched particle (ties: the smallest id).
- A particle is *recovered* (G3) when one track holds it in at least 80% of its visible frames and
  that track contains no point of any other particle (no identity switch).
- A particle is *isolated* if it never comes within 6 px of another visible particle; the others
  are *crowded*. Crowding, not noise, is the main failure down to SNR 3 (T2-T4), so most metrics
  are also reported for the two groups separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

CUTOFF = 3.0  # px: farther than this, a mark does not count as finding the torch (architecture D8)
ISOLATION = 6.0  # px: a particle never this close to another is "isolated"
RECOVERED_SHARE = 0.8  # one track must hold a particle in this share of its visible frames
UNCLASSIFIED = "unclassified"  # the label classify.py gives tracks too short to fit
_FAR = 1e6  # cost given to pairs beyond the cut-off, so the solver never prefers them


# ---------- matching ----------


def match_frame(
    true_xy: np.ndarray, found_xy: np.ndarray, cutoff: float = CUTOFF
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair true torches with found marks in one photo, one to one, keeping the total distance smallest.

    Pairs farther apart than `cutoff` px are made prohibitively expensive before solving, so the
    solver never gives up a close pair to shorten a far one, and they are then dropped.
    Returns (true index, found index, distance in px) for every kept pair.
    """
    true_xy = np.asarray(true_xy, dtype=np.float64).reshape(-1, 2)
    found_xy = np.asarray(found_xy, dtype=np.float64).reshape(-1, 2)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    if len(true_xy) == 0 or len(found_xy) == 0:
        return empty
    d = np.hypot(true_xy[:, None, 0] - found_xy[None, :, 0], true_xy[:, None, 1] - found_xy[None, :, 1])
    rows, cols = linear_sum_assignment(np.where(d > cutoff, _FAR, d))
    keep = d[rows, cols] <= cutoff
    return rows[keep].astype(np.int64), cols[keep].astype(np.int64), d[rows[keep], cols[keep]]


def match_points(truth: pd.DataFrame, points: pd.DataFrame, cutoff: float = CUTOFF) -> pd.DataFrame:
    """Find which true torch each found point marks, frame by frame.

    `points` needs columns frame, x, y (detections or track points). Returns a table with the
    same index: `owner` (the true particle id, -1 if unmatched) and `error` (distance to it in px,
    NaN if unmatched).
    """
    owner = np.full(len(points), -1, dtype=np.int64)
    error = np.full(len(points), np.nan)
    truth_by_frame = dict(list(_visible(truth).groupby("frame")))
    found = points[["frame", "x", "y"]].reset_index(drop=True)
    for f, ff in found.groupby("frame"):
        tf = truth_by_frame.get(f)
        if tf is None:
            continue
        ti, fi, d = match_frame(tf[["x", "y"]].to_numpy(), ff[["x", "y"]].to_numpy(), cutoff)
        rows = ff.index.to_numpy()[fi]
        owner[rows] = tf["particle"].to_numpy()[ti]
        error[rows] = d
    return pd.DataFrame({"owner": owner, "error": error}, index=points.index)


def isolated_particles(truth: pd.DataFrame, distance: float = ISOLATION) -> np.ndarray:
    """Particles that never come within `distance` px of another visible particle, as sorted ids.

    Two spots closer than about 4 px merge into one glow (T2), so particles that keep their
    distance show what the pipeline does without the crowding limit.
    """
    vis = _visible(truth)
    crowded: set[int] = set()
    for _, tf in vis.groupby("frame"):
        if len(tf) < 2:
            continue
        xy = tf[["x", "y"]].to_numpy()
        d, _ = cKDTree(xy).query(xy, k=2)
        crowded.update(tf["particle"].to_numpy()[d[:, 1] < distance].tolist())
    return np.array(sorted(set(vis["particle"].tolist()) - crowded), dtype=np.int64)


# ---------- detection ----------


def detection_metrics(
    truth: pd.DataFrame, detections: pd.DataFrame, cutoff: float = CUTOFF, isolated: np.ndarray | None = None
) -> dict:
    """How many torches were found (recall), how many marks were real (precision), and how far off they were.

    Pooled over every frame. RMS error is in px over matched pairs. With `isolated` (particle ids),
    recall and RMS error are also given for isolated and for crowded particles. A false mark
    belongs to no particle, so precision has no subsets.
    """
    vis = _visible(truth)
    m = match_points(truth, detections, cutoff)
    matched = m[m["owner"] >= 0]
    out = {
        "n_true": len(vis),
        "n_detections": len(detections),
        "n_matched": len(matched),
        "precision": _ratio(len(matched), len(detections)),
        "recall": _ratio(len(matched), len(vis)),
        "rms_error": _rms(matched["error"]),
    }
    if isolated is not None:
        for name, members in _subsets(vis["particle"], isolated):
            group = matched[matched["owner"].isin(members)]
            out[f"recall_{name}"] = _ratio(len(group), int(vis["particle"].isin(members).sum()))
            out[f"rms_{name}"] = _rms(group["error"])
    return out


# ---------- tracks ----------


def assign_owners(truth: pd.DataFrame, tracks: pd.DataFrame, cutoff: float = CUTOFF) -> pd.DataFrame:
    """Copy of the track table with an `owner` column: the true torch behind each track point (-1 if none)."""
    return tracks.assign(owner=match_points(truth, tracks, cutoff)["owner"])


def track_table(owned: pd.DataFrame) -> pd.DataFrame:
    """One row per track: which torch it follows most (owner) and how faithfully.

    Columns: particle (track id), n_points, matched_points, owner (-1 if no point matched),
    owner_points, foreign_points (points of another torch), purity (owner_points / n_points;
    unmatched points count against it) and switches (times the matched torch changes along the
    track, in frame order).
    """
    rows = []
    for pid, tr in owned.sort_values(["particle", "frame"]).groupby("particle", sort=True):
        seq = tr["owner"].to_numpy()
        seq = seq[seq >= 0]
        owner = int(np.bincount(seq).argmax()) if len(seq) else -1  # argmax: smallest id on a tie
        owner_points = int((seq == owner).sum()) if len(seq) else 0
        rows.append(
            {
                "particle": pid,
                "n_points": len(tr),
                "matched_points": len(seq),
                "owner": owner,
                "owner_points": owner_points,
                "foreign_points": len(seq) - owner_points,
                "purity": owner_points / len(tr),
                "switches": int(np.count_nonzero(seq[1:] != seq[:-1])),
            }
        )
    columns = ["particle", "n_points", "matched_points", "owner", "owner_points", "foreign_points", "purity", "switches"]
    table = pd.DataFrame(rows, columns=columns)
    ints = [c for c in columns if c != "purity"]
    return table.astype({c: np.int64 for c in ints}).astype({"purity": np.float64})


def track_metrics(truth: pd.DataFrame, owned: pd.DataFrame, isolated: np.ndarray | None = None) -> dict:
    """Did each track follow one torch, and was each torch followed by one track?

    `owned` is the output of `assign_owners`. Returns n_tracks, purity (pooled over all track
    points), switches, recovered (G3: one switch-free track holds the torch in >= 80% of its
    visible frames), one_track (the same without the switch-free condition, T3's number),
    coverage (mean over torches of the largest share of its visible frames held by one track),
    fragments (sum over torches of the number of tracks it appears in, minus one; a one-point
    excursion into a neighbour's track counts) and spurious (tracks with fewer than half their
    points matched); with `isolated`, purity and recovered also per subset.
    """
    table = track_table(owned)
    vis = _visible(truth)
    n_frames = vis.groupby("particle").size()  # visible frames per true particle

    # points of each torch in each track, and the matched points of each track
    hits = owned[owned["owner"] >= 0].groupby(["owner", "particle"]).size().rename("hits").reset_index()
    hits = hits.merge(table[["particle", "matched_points"]], on="particle")
    hits["share"] = hits["hits"].to_numpy() / n_frames.reindex(hits["owner"]).to_numpy()
    hits["clean"] = hits["hits"] == hits["matched_points"]  # the track holds no other torch
    long_enough = hits["share"] >= RECOVERED_SHARE
    recovered_ids = set(hits.loc[long_enough & hits["clean"], "owner"])
    one_track_ids = set(hits.loc[long_enough, "owner"])
    best = hits.groupby("owner")["share"].max().reindex(n_frames.index, fill_value=0.0)
    n_tracks_each = hits.groupby("owner").size().reindex(n_frames.index, fill_value=0)

    particles = n_frames.index.to_numpy()
    out = {
        "n_tracks": len(table),
        "purity": _ratio(int(table["owner_points"].sum()), int(table["n_points"].sum())),
        "switches": int(table["switches"].sum()),
        "recovered": _share_in(particles, recovered_ids),
        "one_track": _share_in(particles, one_track_ids),
        "coverage": float(best.mean()) if len(best) else float("nan"),
        "fragments": int((n_tracks_each - 1).clip(lower=0).sum()),
        "spurious": int((table["matched_points"] < table["n_points"] / 2).sum()),
    }
    if isolated is not None:
        for name, members in _subsets(pd.Series(particles), isolated):
            group = table[table["owner"].isin(members)]
            out[f"purity_{name}"] = _ratio(int(group["owner_points"].sum()), int(group["n_points"].sum()))
            out[f"recovered_{name}"] = _share_in(np.asarray(members), recovered_ids)
    return out


# ---------- classification ----------


def label_table(
    truth: pd.DataFrame, owned: pd.DataFrame, labels: pd.DataFrame, isolated: np.ndarray | None = None
) -> pd.DataFrame:
    """One row per track: how faithfully it follows its torch, its label, and whether the label is right.

    The `track_table` columns plus: label (from classify), true_motion (of the owner; missing (NaN) if the
    track has no owner), graded (labelled and owned, so it counts towards accuracy), correct
    (graded and label = true motion) and isolated (the owner is an isolated particle; always
    False without `isolated`).
    """
    table = track_table(owned)
    if set(table["particle"]) != set(labels["particle"]):
        raise ValueError("labels and tracks do not describe the same tracks")
    motion = truth.groupby("particle")["motion"].first()
    table = table.merge(labels[["particle", "label"]], how="left", on="particle", validate="one_to_one")
    owned_track = table["owner"] >= 0
    table["true_motion"] = np.where(owned_track, motion.reindex(table["owner"]).to_numpy(), None)
    table["graded"] = (table["label"] != UNCLASSIFIED) & owned_track
    table["correct"] = table["graded"] & (table["label"] == table["true_motion"])
    iso = np.asarray(isolated if isolated is not None else [], dtype=np.int64)
    table["isolated"] = table["owner"].isin(iso)
    return table


def classification_metrics(
    truth: pd.DataFrame, owned: pd.DataFrame, labels: pd.DataFrame, isolated: np.ndarray | None = None
) -> dict:
    """Was each track called wanderer (diffusive) or traveller (directed) correctly?

    A track is graded when it has a label other than unclassified and an owner. Accuracy = share
    of graded tracks whose label equals the true motion of their owner. Also reported: the share
    of truly directed and of truly diffusive tracks labelled right, the share of tracks and of
    track points that got a label, and (with `isolated`) accuracy per subset. Each track counts
    once, so a torch split into two labelled tracks counts twice.
    """
    table = label_table(truth, owned, labels, isolated)
    labelled = table["label"] != UNCLASSIFIED
    graded = table[table["graded"]]
    out = {
        "n_graded": len(graded),
        "accuracy": _mean(graded["correct"]),
        "directed_correct": _mean(graded.loc[graded["true_motion"] == "directed", "correct"]),
        "diffusive_correct": _mean(graded.loc[graded["true_motion"] == "diffusive", "correct"]),
        "classified_tracks": _ratio(int(labelled.sum()), len(table)),
        "classified_points": _ratio(int(table.loc[labelled, "n_points"].sum()), int(table["n_points"].sum())),
    }
    if isolated is not None:
        out["accuracy_isolated"] = _mean(graded.loc[graded["isolated"], "correct"])
        out["accuracy_crowded"] = _mean(graded.loc[~graded["isolated"], "correct"])
    return out


# ---------- everything at once ----------


def evaluate(
    truth: pd.DataFrame,
    detections: pd.DataFrame,
    tracks: pd.DataFrame,
    labels: pd.DataFrame,
    cutoff: float = CUTOFF,
    isolation: float = ISOLATION,
) -> dict:
    """Grade one video's detections, tracks and labels against its answer key, in one flat dictionary."""
    isolated = isolated_particles(truth, isolation)
    owned = assign_owners(truth, tracks, cutoff)
    n_particles = int(_visible(truth)["particle"].nunique())
    return {
        "n_particles": n_particles,
        "n_isolated": len(isolated),
        **detection_metrics(truth, detections, cutoff, isolated),
        **track_metrics(truth, owned, isolated),
        **classification_metrics(truth, owned, labels, isolated),
    }


# ---------- small helpers ----------


def _visible(truth: pd.DataFrame) -> pd.DataFrame:
    """Rows of the answer key where the torch is inside the picture."""
    return truth[truth["visible"].astype(bool)]


def _subsets(particles: pd.Series, isolated: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The isolated particles and the crowded ones (every other particle in `particles`)."""
    everyone = np.unique(np.asarray(particles))
    iso = np.intersect1d(everyone, np.asarray(isolated, dtype=np.int64))
    return [("isolated", iso), ("crowded", np.setdiff1d(everyone, iso))]


def _ratio(num: float, den: float) -> float:
    """num / den, or NaN when there is nothing to divide by."""
    return float(num) / float(den) if den else float("nan")


def _mean(values: pd.Series) -> float:
    """Mean of a column of True/False or numbers, NaN if it is empty."""
    return float(values.astype(float).mean()) if len(values) else float("nan")


def _rms(errors: pd.Series) -> float:
    """Root-mean-square of distances, NaN if there are none."""
    return float(np.sqrt(np.mean(np.square(errors.to_numpy())))) if len(errors) else float("nan")


def _share_in(ids: np.ndarray, chosen: set) -> float:
    """Share of `ids` that are in `chosen`, NaN for an empty list."""
    return float(np.mean([i in chosen for i in ids])) if len(ids) else float("nan")
