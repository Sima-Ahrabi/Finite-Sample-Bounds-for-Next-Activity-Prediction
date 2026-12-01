"""State abstractions of a prefix (van der Aalst, Schonenberg & Song 2011).

At a fixed prediction point (after t events) every prefix has length t, so the
abstractions below are applied to the whole prefix:

    sequence : the ordered prefix                     (keeps order and repetitions)
    multiset : how many times each activity occurred  (drops order)
    set      : which activities occurred              (drops order and repetitions)

Comparisons that change ONE thing at a time:
    order       = sequence vs multiset
    repetitions = multiset vs set
"""
from collections import Counter


def sequence(prefix):
    return tuple(prefix)


def multiset(prefix):
    return tuple(sorted(Counter(prefix).items()))


def set_(prefix):
    return tuple(sorted(set(prefix)))


ABSTRACTIONS = {"sequence": sequence, "multiset": multiset, "set": set_}
# back-off chains for the trained rules: each step is a function of the one before,
# so a rule for `sequence` only ever uses information contained in the sequence
CHAINS = {"sequence": ["sequence", "multiset", "set"],
          "multiset": ["multiset", "set"],
          "set": ["set"]}
COMPARISONS = {"order": ("sequence", "multiset"), "repetitions": ("multiset", "set")}
