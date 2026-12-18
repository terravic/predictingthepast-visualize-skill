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

import os
import subprocess
import sys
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


def test_preprocess_latin_leiden_brackets_before_numerals():
  raw = "a[v]gustus fil[i]us [c]aesar dom[i]n[i] te[m]plum vi[x]it legio XIV"
  cleaned = preprocess_latin(raw)
  assert cleaned == "avgustus filius caesar domini templum vixit legio 0"
  # Idempotence check
  assert preprocess_latin(cleaned) == cleaned


def test_preprocess_cli_fail_closed_flags_and_invalid_gaps(tmp_path, project_root):
  script = os.path.join(project_root, "scripts", "preprocess.py")

  # Empty --input fails closed instead of open(None)
  res = subprocess.run(
      [sys.executable, script, "--language=latin", "--input="],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res.returncode == 1
  assert "ERROR:" in res.stderr

  # Empty/whitespace --input_file fails closed (parity with --input)
  empty_file = tmp_path / "empty.txt"
  empty_file.write_text("   \n", encoding="utf-8")
  res_empty_file = subprocess.run(
      [sys.executable, script, "--language=latin", f"--input_file={empty_file}"],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_empty_file.returncode == 1
  assert "ERROR:" in res_empty_file.stderr

  # Missing --input_file fails closed cleanly
  res_missing = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          f"--input_file={tmp_path / 'does_not_exist.txt'}",
      ],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_missing.returncode == 1
  assert "ERROR:" in res_missing.stderr

  # Empty --output_file fails closed instead of writing stdout
  res = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          "--input=primurudem basilia donat in templum martis",
          "--output_file=",
      ],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res.returncode == 1
  assert "ERROR:" in res.stderr

  # Non-existent parent directory for --output_file is created cleanly
  nested_out = tmp_path / "nested" / "dir" / "cleaned.txt"
  res_nested = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          "--input=Primurudem basilia donat in templum martis",
          f"--output_file={nested_out}",
      ],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_nested.returncode == 0
  assert nested_out.read_text(encoding="utf-8") == "primurudem basilia donat in templum martis"

  # Invalid gap markers (##, ?#, #?) fail closed
  for bad in ("donat in ##rtis", "donat in ?#rtis", "donat in #?rtis"):
    res = subprocess.run(
        [sys.executable, script, "--language=latin", f"--input={bad}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res.returncode == 1
    assert "ERROR:" in res.stderr


def test_preprocess_cli_utf8_stdio_and_bom_input(tmp_path, project_root):
  script = os.path.join(project_root, "scripts", "preprocess.py")

  # Simulate Windows cp1252 console encoding with Greek text
  env = os.environ.copy()
  env["PYTHONIOENCODING"] = "cp1252"
  res = subprocess.run(
      [
          sys.executable,
          script,
          "--language=greek",
          "--input=ἔτους σ μηνὸς πανήμου ἀγαθῇ τύχῃ",
      ],
      capture_output=True,
      env=env,
  )
  assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
  out = res.stdout.decode("utf-8")
  assert "ετους" in out
  assert "πανημου" in out

  # BOM-prefixed input file
  bom_file = tmp_path / "bom.txt"
  bom_file.write_bytes(b"\xef\xbb\xbfPrimurudem basilia donat in templum martis")
  res2 = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          f"--input_file={bom_file}",
      ],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res2.returncode == 0
  assert not res2.stdout.startswith("\ufeff")
  assert "primurudem basilia" in res2.stdout
