"""Word-change features (M12): how the record's name differs from the S1's, word by word.

Each removed S1 word is first explained, where possible, as a typo or letter scramble of an added
word (character ratio >= 60, or the same letters >= 70). Added words left over are noise words or
sibling words of the country's unsupervised vocabulary, or unexplained content words. On US/India
train pairs whose names differ by exactly one replaced word, a typo/scramble is a true match 80% of
the time, a noise word 76%, an unexplained content word only 12%. The features use no labels and no
language-specific list, so they carry over to France (e.g. "Jardins Club" vs "Jardins Primaire").
"""
from __future__ import annotations

from rapidfuzz import fuzz

WC = ["wc_typo", "wc_add_noise", "wc_add_sib", "wc_add_content", "wc_mis_content", "wc_swap_sim", "wc_swap_lsim"]
TYPO_RATIO, TYPO_LETTERS = 60.0, 70.0


def letters(w: str) -> str:
    return "".join(sorted(w))


def is_typo(a: str, b: str) -> bool:
    """b is a typo or a letter scramble of a (e.g. 'partners' / 'ptrnrsa')."""
    return fuzz.ratio(a, b) >= TYPO_RATIO or fuzz.ratio(letters(a), letters(b)) >= TYPO_LETTERS


def word_changes(ext: str, mis: str, sib: set, noise: set) -> tuple[float, ...]:
    """ext / mis: '|'-joined words added to / missing from the record name (features.sibling.name_diff).

    Returns (typo pairs, added noise words, added sibling words, added content words, removed content
    words, char ratio of a single swap, same-letters ratio of a single swap); the swap ratios are -1
    unless exactly one word was removed and one added."""
    e = [t for t in ext.split("|") if t]
    m = [t for t in mis.split("|") if t]
    swap = (fuzz.ratio(m[0], e[0]), fuzz.ratio(letters(m[0]), letters(e[0]))) if len(e) == 1 and len(m) == 1 else (-1.0, -1.0)
    left, typo, mis_content = list(e), 0, 0
    for w in m:                                                    # greedy: the most similar added word explains it
        best = max(((fuzz.ratio(w, x), i) for i, x in enumerate(left) if is_typo(w, x)), default=None)
        if best is None:
            mis_content += 1
        else:
            left.pop(best[1])
            typo += 1
    n_noise, n_sib = sum(x in noise for x in left), sum(x in sib for x in left)
    return float(typo), float(n_noise), float(n_sib), float(len(left) - n_noise - n_sib), float(mis_content), *swap
