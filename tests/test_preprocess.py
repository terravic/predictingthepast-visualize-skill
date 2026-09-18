# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for scripts/preprocess.py."""

import pytest
from preprocess import (
    strip_accents,
    numerals_to_zero,
    greek_numerals_to_zero,
    validate_restoration_markers,
    preprocess_latin,
    preprocess_greek,
    LATIN_ALPHABET,
    GREEK_ALPHABET,
    SPECIAL_CHARS,
)


def test_strip_accents():
  assert strip_accents("ἄρχοντος") == "αρχοντος"
  assert strip_accents("μήνυτος") == "μηνυτος"
  assert strip_accents("πάνημου") == "πανημου"


def test_numerals_to_zero_arabic():
  assert numerals_to_zero("vixit annis 45") == "vixit annis 0"
  assert numerals_to_zero("anno 1234") == "anno 0"


def test_numerals_to_zero_roman():
  assert numerals_to_zero("trib pot iii cos ii") == "trib pot 0 cos 0"
  assert numerals_to_zero("legio xiv gemina") == "legio 0 gemina"
  assert numerals_to_zero("vixit annis lxxxv") == "vixit annis 0"


def test_greek_numerals_to_zero():
  assert greek_numerals_to_zero("ετους 12") == "ετους 0"


def test_validate_restoration_markers_valid():
  assert validate_restoration_markers("donat in ??????????rtis") == []
  assert validate_restoration_markers("donat in #rtis") == []
  assert validate_restoration_markers("text with - and _ chars") == []


def test_validate_restoration_markers_invalid():
  errors = validate_restoration_markers("text with ## double hash")
  assert len(errors) == 1
  assert "Consecutive ##" in errors[0]

  errors_adj1 = validate_restoration_markers("text with ?# adjacent")
  assert len(errors_adj1) == 1
  assert "Adjacent ?# or #?" in errors_adj1[0]

  errors_adj2 = validate_restoration_markers("text with #? adjacent")
  assert len(errors_adj2) == 1
  assert "Adjacent ?# or #?" in errors_adj2[0]


def test_preprocess_latin_cleaning():
  raw = "Primurudem [Basilia] (donat) in <templum> ??????????rtis III!"
  cleaned = preprocess_latin(raw)
  expected = "primurudem basilia donat in templum ??????????rtis 0"
  assert cleaned == expected

  # Ensure all characters are in allowed set
  allowed = set(LATIN_ALPHABET + SPECIAL_CHARS)
  for c in cleaned:
    assert c in allowed, f"Unexpected character {c!r} in cleaned Latin"


def test_preprocess_greek_cleaning():
  raw = "ἔτους ϲ΄ 〚μηνὸς〛 {editorial note} <πανήμου> ??????????? alpha"
  cleaned = preprocess_greek(raw)
  assert "σ" in cleaned  # lunate sigma converted
  assert "editorial note" not in cleaned  # curly brackets removed
  assert "μηνος" in cleaned  # double bracket contents kept
  assert "πανημου" in cleaned  # angle bracket contents kept

  allowed = set(GREEK_ALPHABET + SPECIAL_CHARS)
  for c in cleaned:
    assert c in allowed, f"Unexpected character {c!r} in cleaned Greek"
