"""Per-frame and cumulative livestock counts based on confirmed YOLO track IDs."""
from collections import Counter, deque
from dataclasses import dataclass, field

LABELS = {"cow": "Sapi", "goat": "Kambing", "sheep": "Domba"}
ALIASES = {"cow": "cow", "sapi": "cow", "cattle": "cow",
           "goat": "goat", "kambing": "goat", "sheep": "sheep", "domba": "sheep"}


def canonical(value):
    return ALIASES.get(str(value).strip().lower())


@dataclass
class Track:
    votes: deque = field(default_factory=lambda: deque(maxlen=15))
    frames_seen: int = 0
    last_seen: int = 0
    counted_class: str | None = None

    def label(self):
        if not self.votes:
            return None
        # Weighted voting by confidence, to reduce flickering class labels.
        scores = Counter()
        for cls, confidence in self.votes:
            scores[cls] += confidence
        return scores.most_common(1)[0][0]


class CumulativeCounter:
    def __init__(self, min_frames=3):
        self.min_frames = int(min_frames)
        self.frame = 0
        self.tracks = {}
        self.totals = Counter()
        self.visible = Counter()
        self.events = []
        self.history = []
        self.untracked = 0

    def update(self, detections, fps=25.0):
        """Process each video frame once. Detections have id, cls, conf keys.

        An ID is counted only once, after appearing in min_frames frames.
        Short-lived detections with missing IDs are not counted cumulatively.
        """
        self.frame += 1
        self.visible = Counter()
        self.untracked = 0
        seen_this_frame = set()
        for det in detections:
            cls = canonical(det.get("cls"))
            if cls is None:
                continue
            tid = det.get("id")
            if tid is None:
                self.visible[cls] += 1
                self.untracked += 1
                continue
            tid = int(tid)
            if tid in seen_this_frame:
                continue
            seen_this_frame.add(tid)
            state = self.tracks.setdefault(tid, Track())
            state.votes.append((cls, float(det.get("conf", 1))))
            state.frames_seen += 1
            state.last_seen = self.frame
            predicted = state.counted_class or state.label()
            self.visible[predicted] += 1
            if state.counted_class is None and state.frames_seen >= self.min_frames:
                state.counted_class = state.label()
                self.totals[state.counted_class] += 1
                self.events.append({
                    "Frame": self.frame,
                    "Waktu (detik)": round((self.frame - 1) / fps, 2) if fps > 0 else 0,
                    "Track ID": tid,
                    "Jenis ternak": LABELS[state.counted_class],
                    "Confidence terakhir": round(float(det.get("conf", 1)), 3),
                })
        record = {"Frame": self.frame, "Waktu (detik)": round((self.frame - 1) / fps, 2) if fps > 0 else 0}
        for key, label in LABELS.items():
            record[f"Total {label}"] = self.totals[key]
            record[f"Terlihat {label}"] = self.visible[key]
        self.history.append(record)

    def cumulative(self):
        return {k: self.totals[k] for k in LABELS}

    def current(self):
        return {k: self.visible[k] for k in LABELS}
