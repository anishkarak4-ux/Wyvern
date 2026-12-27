"""
phonetic.py - Phonetic name matching across English and Indian scripts

Lexical features compare spelling, so they miss names that only sound alike
("Sharma" / "Sharmaa") and score zero across scripts ("Modern Finance" /
"मॉडर्न फाइनेंस"). This module romanizes names written in nine Indian scripts,
reduces each word to its Soundex code, and turns the comparison into four
pairwise features.

Added after the competition. The submitted 46-feature model and its reported
scores do not use these features.

Pass raw names, not `norm_name`: clean_text() drops Indian vowel signs.
"""

import re
import unicodedata

import numpy as np
from rapidfuzz import distance

from src.features.pair_features import FEATURE_NAMES, extract_pair_features
from src.preprocessing.normalization import clean_text, strip_legal_suffixes

PHONETIC_FEATURE_NAMES = [
    "name_soundex_first_match",
    "name_soundex_jaccard",
    "name_romanized_jaro_winkler",
    "name_scripts_differ",
]
EXTENDED_FEATURE_NAMES = FEATURE_NAMES + PHONETIC_FEATURE_NAMES

# Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and Malayalam
INDIC_RANGE = re.compile(r"[\u0900-\u0D7F]")
VIRAMA = "\u094D"
NUKTA = "\u093C"

# Letters without a Devanagari counterpart at the same position
SPECIAL_LETTERS = {
    "\u0A70": "ं", "\u0A71": "",  # Gurmukhi tippi and addak
    "\u0D7A": "ण्", "\u0D7B": "न्", "\u0D7C": "र्", "\u0D7D": "ल्", "\u0D7E": "ळ्",  # Malayalam chillus
    "\u09CE": "त्",  # Bengali khanda ta
}

INDEPENDENT_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ऍ": "e", "ऎ": "e", "ए": "e", "ऒ": "o", "ऐ": "ai", "ऑ": "o", "ओ": "o", "औ": "au",
}
VOWEL_SIGNS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "ॅ": "e", "ॆ": "e", "े": "e", "ॊ": "o", "ै": "ai", "ॉ": "o", "ो": "o", "ौ": "au",
}
CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "ऩ": "n", "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ऱ": "r", "ऴ": "l", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
NASAL_SIGNS = {"ं": "n", "ँ": "n"}

# Legal suffixes as they appear in Indian scripts, after romanization
ROMANIZED_LEGAL_SUFFIXES = {
    "praivet", "piraivet", "praivarr", "prai", "pra",
    "limited", "limitid", "limitet", "limirrad", "li",
    "kanpani", "kampani",
}

# English spellings rewritten to the sound they make: (pattern, replacement)
SPELLING_TO_SOUND = [
    (re.compile(r"^kn"), "n"),
    (re.compile(r"^w"), "v"),
    (re.compile(r"ph"), "f"),
    (re.compile(r"tio"), "shio"),
]

SOUNDEX_CODES = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}


def to_devanagari(text):
    """Map other Indian scripts to Devanagari. Unicode lays out their letters in the same order."""
    out = []
    for char in text:
        if char in SPECIAL_LETTERS:
            out.append(SPECIAL_LETTERS[char])
        elif "\u0980" <= char <= "\u0D7F":
            out.append(chr(0x0900 + (ord(char) & 0x7F)))
        else:
            out.append(char)
    return "".join(out)


def romanize_word(word):
    """Romanize one Devanagari word, dropping the unspoken final 'a'."""
    out = []
    inherent = False  # True when the last consonant still carries its default 'a'
    for char in word:
        if char in CONSONANTS:
            if inherent:
                out.append("a")
            out.append(CONSONANTS[char])
            inherent = True
        elif char in VOWEL_SIGNS:
            out.append(VOWEL_SIGNS[char])
            inherent = False
        elif char == VIRAMA:
            inherent = False
        elif char == NUKTA:
            if out and out[-1] == "s":
                out[-1] = "sh"  # Punjabi writes 'sh' as a dotted 's'
        else:
            if inherent:
                out.append("a")
            inherent = False
            out.append(INDEPENDENT_VOWELS.get(char) or NASAL_SIGNS.get(char) or char)
    return "".join(out)


def romanize(text):
    """Return a lowercase Latin version of a name in Latin or Indian script."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    words = []
    for word in text.split():
        if INDIC_RANGE.search(word):
            word = romanize_word(to_devanagari(word))
        words.append(word)
    ascii_text = unicodedata.normalize("NFKD", " ".join(words)).encode("ascii", "ignore").decode("ascii")
    return clean_text(ascii_text)


def soundex(word):
    """American Soundex: the first letter and three digits, or '' without letters."""
    letters = [char for char in word.lower() if "a" <= char <= "z"]
    if not letters:
        return ""
    code = letters[0].upper()
    previous = SOUNDEX_CODES.get(letters[0], "")
    for char in letters[1:]:
        digit = SOUNDEX_CODES.get(char, "")
        if digit and digit != previous:
            code += digit
            if len(code) == 4:
                break
        if char not in "hw":  # h and w don't separate equal sounds
            previous = digit
    return code.ljust(4, "0")


def spell_by_sound(word):
    for pattern, replacement in SPELLING_TO_SOUND:
        word = pattern.sub(replacement, word)
    return word


def get_phonetic_tokens(name):
    """Romanized significant words of a name, spelled by sound and without legal suffixes."""
    tokens = strip_legal_suffixes(romanize(name)).split()
    kept = [token for token in tokens if token not in ROMANIZED_LEGAL_SUFFIXES]
    return [spell_by_sound(token) for token in kept or tokens]


def extract_phonetic_features(name_a, name_b):
    """Return the four PHONETIC_FEATURE_NAMES values for two raw business names."""
    feats = np.zeros(len(PHONETIC_FEATURE_NAMES), dtype=np.float32)
    tokens_a, tokens_b = get_phonetic_tokens(name_a), get_phonetic_tokens(name_b)
    if not tokens_a or not tokens_b:
        return feats

    codes_a = [code for code in map(soundex, tokens_a) if code]
    codes_b = [code for code in map(soundex, tokens_b) if code]
    if codes_a and codes_b:
        feats[0] = float(codes_a[0] == codes_b[0])
        feats[1] = len(set(codes_a) & set(codes_b)) / len(set(codes_a) | set(codes_b))
    feats[2] = distance.JaroWinkler.similarity(" ".join(tokens_a), " ".join(tokens_b))
    feats[3] = float(bool(INDIC_RANGE.search(str(name_a))) != bool(INDIC_RANGE.search(str(name_b))))
    return feats


def extract_extended_pair_features(s1_rep, t_rep, s1_raw_name, t_raw_name, blocking_provenance=None, is_s3=False):
    """The 46 submitted features followed by the phonetic ones, in EXTENDED_FEATURE_NAMES order."""
    return np.concatenate([
        extract_pair_features(s1_rep, t_rep, blocking_provenance, is_s3),
        extract_phonetic_features(s1_raw_name, t_raw_name),
    ])
