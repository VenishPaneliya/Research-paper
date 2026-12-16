"""Synthetic segmentation edge cases (spaCy en_core_web_sm required)."""
import pytest

from hallucination_mg.segment.segmenter import Segmenter, check_invariants

ABBR = ["St.", "Ave.", "Dr.", "Mr.", "Mrs.", "Ms.", "No.", "approx.", "e.g.", "i.e.", "etc.", "vs.", "Inc.", "Ltd.", "Co.",
        "U.S.", "a.m.", "p.m."]


@pytest.fixture(scope="module")
def seg():
    return Segmenter("en_core_web_sm", ABBR, 3)


def test_basic_offsets(seg):
    t = "Dr. Smith opened the clinic on Main St. in 2011. It now has 14 staff. Revenue rose 3.5% to $1,200,000."
    s = seg.split(t)
    check_invariants(t, s)
    assert len(s) == 3, [x.text for x in s]
    assert s[0].text.startswith("Dr. Smith") and "Main St. in 2011." in s[0].text
    assert "3.5%" in s[2].text


def test_bullets_and_newlines(seg):
    t = "The business offers:\n1. Free WiFi.\n2. Outdoor seating\n- Open until 9 p.m. daily."
    s = seg.split(t)
    check_invariants(t, s)
    texts = [x.text for x in s]
    assert any(x.startswith("1.") and "WiFi" in x for x in texts)   # list marker merged with its item
    assert any("Outdoor seating" in x for x in texts)
    out = next(x for x in s if "Outdoor seating" in x.text)
    assert out.flags.get("incomplete") == 1                         # no terminal punctuation


def test_crlf_and_empty(seg):
    t = "First sentence here.\r\n\r\nSecond sentence here."
    s = seg.split(t)
    check_invariants(t, s)
    assert len(s) == 2
    assert seg.split("") == [] and seg.split("   \n ") == []
