"""
Unit tests for src.features.phonetic
"""

import numpy as np
import pytest

from src.features.pair_features import FEATURE_NAMES
from src.features.phonetic import (
    EXTENDED_FEATURE_NAMES,
    PHONETIC_FEATURE_NAMES,
    extract_extended_pair_features,
    extract_phonetic_features,
    get_phonetic_tokens,
    romanize,
    soundex,
)
from src.preprocessing.normalization import get_record_representations

SAME_NAMES = [
    ("Modern Finance", "मॉडर्न फाइनेंस"),
    ("Bharat Electronics Pvt Ltd", "भारत इलेक्ट्रॉनिक्स प्राइवेट लिमिटेड"),
    ("Sharma Traders", "शर्मा ट्रेडर्स"),
    ("Lakshmi Textiles", "लक्ष्मी टेक्सटाइल्स"),
    ("Gupta Medical Store", "गुप्ता मेडिकल स्टोर"),
    ("National Motors", "नेशनल मोटर्स"),
    ("Sharma Traders", "ਸ਼ਰਮਾ ਟ੍ਰੇਡਰਜ਼"),
    ("Golden Producer", "గోల్డెన్ ప్రొడ్యూసర్"),
    ("Sharma Traders", "Sharmaa Tradars"),
    ("Philips Lighting", "Filips Lighting"),
    ("Agarwal Sweets", "Aggarwal Sweets"),
]


def feature(values, name):
    return values[PHONETIC_FEATURE_NAMES.index(name)]


@pytest.mark.parametrize("word, code", [
    ("Robert", "R163"), ("Rupert", "R163"), ("Ashcraft", "A261"),
    ("Tymczak", "T522"), ("Honeyman", "H555"), ("Lee", "L000"), ("123", ""),
])
def test_soundex_reference_values(word, code):
    assert soundex(word) == code


@pytest.mark.parametrize("name, expected", [
    ("मॉडर्न फाइनेंस", "modarn fainens"),
    ("भारत", "bharat"),
    ("École Française", "ecole francaise"),
    ("", ""),
    (None, ""),
])
def test_romanize(name, expected):
    assert romanize(name) == expected


@pytest.mark.parametrize("name, expected", [
    ("শর্মা ট্রেডার্স", "sharma tredars"),  # Bengali
    ("ਸ਼ਰਮਾ ਟ੍ਰੇਡਰਜ਼", "sharama tredaraj"),  # Punjabi
    ("વિજય કન્સ્ટ્રક્શન્સ", "vijay kanstrakshans"),  # Gujarati
    ("ଶର୍ମା ଟ୍ରେଡର୍ସ", "sharma tredars"),  # Odia
    ("கிருஷ்ணா", "kirushna"),  # Tamil
    ("గోల్డెన్", "golden"),  # Telugu
    ("ಕೃಷ್ಣ ಟ್ರೇಡರ್ಸ್", "krishn tredars"),  # Kannada
    ("സിൽവർ", "silvar"),  # Malayalam
])
def test_romanize_other_indian_scripts(name, expected):
    assert romanize(name) == expected


@pytest.mark.parametrize("name, expected", [
    ("मॉडर्न प्राइवेट लिमिटेड", ["modarn"]),
    ("గోల్డెన్ ప్రైవేట్ లిమిటెడ్", ["golden"]),
    ("Modern Pvt Ltd", ["modern"]),
    ("लिमिटेड", ["limited"]),  # never returns an empty name
])
def test_legal_suffixes_are_removed(name, expected):
    assert get_phonetic_tokens(name) == expected


@pytest.mark.parametrize("a, b", SAME_NAMES)
def test_names_that_sound_alike_match(a, b):
    feats = extract_phonetic_features(a, b)
    assert feature(feats, "name_soundex_first_match") == 1.0
    assert feature(feats, "name_soundex_jaccard") >= 0.3
    assert feature(feats, "name_romanized_jaro_winkler") >= 0.8


def test_same_businesses_score_higher_than_mixed_up_ones():
    index = PHONETIC_FEATURE_NAMES.index("name_romanized_jaro_winkler")
    unique = list({a: (a, b) for a, b in SAME_NAMES}.values())  # each business once
    same = [extract_phonetic_features(a, b)[index] for a, b in unique]
    mixed = [
        extract_phonetic_features(a, b)[index]
        for i, (a, _) in enumerate(unique) for j, (_, b) in enumerate(unique) if i != j
    ]
    assert min(same) > max(mixed)


def test_cross_script_flag_and_missing_names():
    assert feature(extract_phonetic_features("Modern", "मॉडर्न"), "name_scripts_differ") == 1.0
    assert feature(extract_phonetic_features("Modern", "Modern"), "name_scripts_differ") == 0.0
    for empty in ("", None, "###"):
        assert not extract_phonetic_features("Modern", empty).any()


def test_extended_features_keep_the_submitted_ones_first():
    a = get_record_representations("S1-1", "Modern Finance", "448A Udyog Vihar Gurugram 122016", "India")
    b = get_record_representations("S3-1", "मॉडर्न फाइनेंस", "448A, Udyog Vihar, Gurugram 122016", "India")
    feats = extract_extended_pair_features(a, b, "Modern Finance", "मॉडर्न फाइनेंस", is_s3=True)
    assert len(feats) == len(EXTENDED_FEATURE_NAMES) == 50
    assert EXTENDED_FEATURE_NAMES[:46] == FEATURE_NAMES
    assert np.isfinite(feats).all()
    # Spelling alone sees little in common, but the names sound the same
    assert feats[FEATURE_NAMES.index("name_jaro_winkler")] < 0.5
    assert feats[EXTENDED_FEATURE_NAMES.index("name_romanized_jaro_winkler")] > 0.8
    assert feats[EXTENDED_FEATURE_NAMES.index("name_soundex_first_match")] == 1.0
