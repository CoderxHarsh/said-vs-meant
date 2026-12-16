"""Word-level alignment of what the ASR heard against the target sentence."""
from dataclasses import dataclass


@dataclass
class Slot:
    target: str          # the word the learner was meant to say
    heard: str | None    # the ASR word aligned to it, None if deleted
    prob: float | None   # ASR confidence for that word, if known

    @property
    def same(self) -> bool:
        return self.heard == self.target


def align(target: list[str], heard: list[tuple[str, float | None]]) -> list[Slot]:
    """Levenshtein alignment; returns one Slot per target word.

    Inserted ASR words (extra words with no target) are dropped: we only
    judge the words the learner was meant to say.
    """
    n, m = len(target), len(heard)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if target[i - 1] == heard[j - 1][0] else 1
            cost[i][j] = min(cost[i - 1][j - 1] + sub, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    # Backtrace: exact matches first, then extra ASR words, then missing
    # target words, and substitutions last, so ties keep matches lined up.
    slots: list[Slot] = []
    i, j = n, m
    while i > 0:
        diag = i > 0 and j > 0
        if diag and target[i - 1] == heard[j - 1][0] and cost[i][j] == cost[i - 1][j - 1]:
            slots.append(Slot(target[i - 1], heard[j - 1][0], heard[j - 1][1]))
            i, j = i - 1, j - 1
        elif j > 0 and cost[i][j] == cost[i][j - 1] + 1:
            j -= 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            slots.append(Slot(target[i - 1], None, None))
            i -= 1
        else:
            slots.append(Slot(target[i - 1], heard[j - 1][0], heard[j - 1][1]))
            i, j = i - 1, j - 1
    return slots[::-1]
