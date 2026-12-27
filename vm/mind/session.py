"""Persist feedback events against a fixed encoder and dictionary.

A replayable teaching stream is kept outside the benchmark. Updates replace
events by ID, so corrections and withdrawals cannot leave stale counts.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from tritlab.research import save

from .knowledge import label
from .online import active_symbols, outcome, uniform_order
from .protocol import transfer_data
from .symbols import Dictionary, Feedback, discover, expand, hidden, model_id, symbol


def fingerprint(book):
    return hashlib.sha256(
        json.dumps(book.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def event_id(i):
    return "pool-" + str(int(i))


@dataclass
class Session:
    book: Dictionary
    events: dict

    def __post_init__(self):
        if not isinstance(self.events, dict):
            raise ValueError("expected events by id")
        for k, v in self.events.items():
            label(k)
            if (
                not isinstance(v, list)
                or len(v) != 2
                or type(v[0]) is not int
                or not 0 <= v[0] < len(self.book.vectors)
                or type(v[1]) is not int
                or v[1] not in (-1, 1)
            ):
                raise ValueError("invalid teaching event")

    @property
    def feedback(self):
        f = Feedback(len(self.book.vectors))
        if self.events:
            indices, y = zip(*self.events.values(), strict=True)
            f.update(indices, y)
        return f

    def amend(self, event, i, y):
        return Session(self.book, {**self.events, label(event): [i, y]})

    def retract(self, event):
        events = dict(self.events)
        if label(event) not in events:
            raise ValueError("unknown event")
        del events[event]
        return Session(self.book, events)

    def save(self, path):
        save(
            Path(path),
            dict(
                format="TLTE5",
                book=self.book.to_dict(),
                fingerprint=fingerprint(self.book),
                events=self.events,
            ),
        )

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if (
            not isinstance(obj, dict)
            or obj.get("format") != "TLTE5"
            or set(obj) != {"format", "book", "fingerprint", "events"}
        ):
            raise ValueError("expected TLTE5 teaching file")
        book = Dictionary.from_dict(obj["book"])
        if obj["fingerprint"] != fingerprint(book):
            raise ValueError("dictionary fingerprint mismatch")
        return cls(book, obj["events"])

    def summary(self):
        f = self.feedback
        return dict(
            events=len(self.events),
            symbols=len(self.book.vectors),
            new=len(self.book.vectors) - self.book.first,
            rules={symbol(i): int(s) for i, s in enumerate(f.states()) if s},
        )


def create(model, seed, budget=0, active=False, dataset="digits"):
    if type(budget) is not int or not 0 <= budget <= 1200:
        raise ValueError("budget must be between 0 and 1200")
    if dataset == "digits":
        data, y, _ = transfer_data()
    elif dataset in ("har", "har-offset"):
        from .domains import har

        data, y = har()[2]
    else:
        raise ValueError("unknown dataset")
    if model.width != data.shape[1]:
        raise ValueError("encoder input shape does not match dataset")
    h = hidden(model, data)
    original = discover(h[:480], model_id(model))
    book = expand(original, h[:480], h[480:])
    indices = book.recognize(h)[0]
    queue = uniform_order(len(h), seed)
    if active:
        queue = active_symbols(indices, queue)
    selected = queue[:budget]
    if dataset == "digits":
        observed = outcome(y[selected], seed)
    else:
        from .domains import binary_outcomes

        observed = binary_outcomes(y[selected], seed, "har")
    events = {event_id(i): [int(indices[i]), int(t)] for i, t in zip(selected, observed, strict=True)}
    return Session(book, events)
