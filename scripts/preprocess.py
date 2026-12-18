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

"""Preprocess ancient text for Predicting The Past (Aeneas/Ithaca) inference.

Cleans input text to contain only valid alphabet characters for the specified
language (Latin or Greek), following the conventions from the
predictingthepast library. Handles:
  - Lowercasing and accent removal (Greek).
  - Numeral conversion (Arabic digits -> '0', Roman numerals -> '0').
  - Punctuation removal and editorial bracket stripping.
  - Preservation of restoration markers (?, #) and special chars (-, _, .).
  - Input validation (minimum length, marker constraints).
"""

# /// script
# requires-python = ">=3.10"
# ///

import argparse
import contextlib
import os
import re
import sys
import tempfile
import unicodedata

GREEK_ALPHABET: list[str] = list('αβγδεζηθικλμνξοπρςστυφχψωϛ')
# Classical Latin alphabet: J and W are post-classical additions, not used
# by the predictingthepast model vocabulary (see LatinAlphabet in the library).
LATIN_ALPHABET: list[str] = list('abcdefghiklmnopqrstuvxyz')

SPECIAL_CHARS: list[str] = [' ', '-', '_', '.', '?', '#', '0']

MIN_LEN: int = 25

_ARABIC_DIGITS_RE = re.compile(r'[0-9]+')
# Partitioned non-empty Roman numeral pattern (1..3999) so the regex engine
# never matches empty strings at every word boundary.
_ROMAN_NUMERAL_RE = re.compile(
    r'\b(?:'
    r'm{1,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})'
    r'|(?:cm|cd|dc{0,3}|c{1,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})'
    r'|(?:xc|xl|lx{0,3}|x{1,3})(?:ix|iv|v?i{0,3})'
    r'|(?:ix|iv|vi{0,3}|i{1,3})'
    r')\b'
)
_LATIN_PUNCT_TRANS = str.maketrans('', '', '!,;\xb7')
_SQUARE_BRACKETS_RE = re.compile(r'\[([^\]]*)\]')
_PAREN_BRACKETS_RE = re.compile(r'\(([^\)]*)\)')
_ANGLE_BRACKETS_RE = re.compile(r'<([^>]*)>')
_CURLY_BRACKETS_RE = re.compile(r'{[^}]*}')

_GREEK_PRE_BRACKET_TRANS = str.maketrans({'ϲ': 'σ', '〚': '[', '〛': ']'})
_GREEK_PUNCT_TRANS = str.maketrans({
    ';': '.',
    '\xb7': '.',
    '\u2013': '-',
    '\u2014': '-',
})

# Runs of disallowed chars or spaces collapse to a single space in one C pass.
_LATIN_INVALID_OR_SPACE_RE = re.compile(
    f"[^{''.join(re.escape(c) for c in LATIN_ALPHABET + SPECIAL_CHARS if c != ' ')}]+"
)
_GREEK_INVALID_OR_SPACE_RE = re.compile(
    f"[^{''.join(re.escape(c) for c in GREEK_ALPHABET + SPECIAL_CHARS if c != ' ')}]+"
)


def _strip_editorial_brackets(text: str) -> str:
  """Removes editorial brackets ([...], (...), <...>) while keeping contents."""
  text = _SQUARE_BRACKETS_RE.sub(r'\1', text)
  text = _PAREN_BRACKETS_RE.sub(r'\1', text)
  return _ANGLE_BRACKETS_RE.sub(r'\1', text)


def strip_accents(text: str) -> str:
  """Remove combining diacritical marks (accents) from Greek text.

  Uses Unicode NFD decomposition to separate base letters from combining
  marks, then filters out the marks (category 'Mn').

  Args:
      text: Input text potentially containing accented characters.

  Returns:
      Text with all combining marks removed.
  """
  return ''.join(
      c
      for c in unicodedata.normalize('NFD', text)
      if unicodedata.category(c) != 'Mn'
  )


def numerals_to_zero(text: str) -> str:
  """Replace Arabic digits and Roman numerals with '0' in Latin text.

  Arabic digits: any sequence of [0-9] becomes a single '0'.
  Roman numerals: word-boundary-delimited sequences of m/d/c/l/x/v/i
  are replaced with '0'.

  Args:
      text: Input Latin text.

  Returns:
      Text with numerals replaced by '0'.
  """
  text = _ARABIC_DIGITS_RE.sub('0', text)
  return _ROMAN_NUMERAL_RE.sub('0', text)


def greek_numerals_to_zero(text: str) -> str:
  """Replace Arabic digit sequences with '0' in Greek text.

  Greek numeral notation (e.g. αʹ, βʹ) is handled during accent stripping
  and alphabet filtering. This function normalizes Arabic digits.

  Args:
      text: Input Greek text.

  Returns:
      Text with Arabic digit sequences replaced by '0'.
  """
  return _ARABIC_DIGITS_RE.sub('0', text)


def validate_restoration_markers(text: str) -> list[str]:
  """Check that restoration markers (? and #) follow the required rules.

  Rules:
    - No consecutive '##' (use a single # per unknown-length gap).
    - No adjacent '?#' or '#?' (unknown-length must not abut fixed-length).

  Args:
      text: Preprocessed text containing restoration markers.

  Returns:
      List of error messages. Empty if all markers are valid.
  """
  errors = []

  if '##' in text:
    errors.append('Consecutive ## found. Use a single # per unknown-length gap')

  if '?#' in text or '#?' in text:
    errors.append(
        'Adjacent ?# or #? found. Unknown-length # must not be '
        'adjacent to fixed-length ?'
    )

  return errors


def preprocess_latin(text: str) -> str:
  """Clean Latin epigraphic text for Aeneas inference.

  Processing pipeline:
    1. Lowercase the entire text.
    2. Strip punctuation (!, comma, semicolon, middle dot).
    3. Remove editorial brackets ([...], (...), <...>) keeping their contents.
    4. Convert Arabic digits and Roman numerals to '0'.
    5. Filter to valid Latin alphabet + special characters and collapse spaces.

  Args:
      text: Raw Latin inscription text.

  Returns:
      Cleaned text containing only valid characters.
  """
  text = text.replace('\\n', ' ').replace('\n', ' ').lower()
  text = text.translate(_LATIN_PUNCT_TRANS)
  # Strip Leiden brackets before numeral conversion so restored letters inside
  # words (e.g. a[v]gustus, fil[i]us) are not misread as standalone Roman numerals.
  text = _strip_editorial_brackets(text)
  text = numerals_to_zero(text)
  return _LATIN_INVALID_OR_SPACE_RE.sub(' ', text).strip(' ')


def preprocess_greek(text: str) -> str:
  """Clean Greek epigraphic text for Ithaca inference.

  Processing pipeline:
    1. Lowercase the entire text.
    2. Remove combining diacritical marks (accents).
    3. Convert Arabic digit sequences to '0'.
    4. Normalize lunate sigma (ϲ -> σ) and double brackets (〚/〛 -> [/]).
    5. Strip editorial brackets ([...], (...), <...>) keeping their contents.
    6. Remove curly-bracket editorial comments ({...}).
    7. Normalize semicolon/middle dot to period and en/em-dashes to hyphens.
    8. Filter to valid Greek alphabet + special characters and collapse spaces.

  Args:
      text: Raw Greek inscription text.

  Returns:
      Cleaned text containing only valid characters.
  """
  text = text.replace('\\n', ' ').replace('\n', ' ').lower()
  text = strip_accents(text)
  text = greek_numerals_to_zero(text)
  text = text.translate(_GREEK_PRE_BRACKET_TRANS)
  text = _strip_editorial_brackets(text)
  text = _CURLY_BRACKETS_RE.sub('', text)
  text = text.translate(_GREEK_PUNCT_TRANS)
  return _GREEK_INVALID_OR_SPACE_RE.sub(' ', text).strip(' ')


def main() -> None:
  """Entry point: parse arguments, preprocess text, and validate output."""
  if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
  if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

  parser = argparse.ArgumentParser(
      description='Preprocess text for Predicting The Past inference.'
  )
  parser.add_argument(
      '--language',
      required=True,
      choices=['latin', 'greek'],
      help='Language of the input text.',
  )
  input_group = parser.add_mutually_exclusive_group(required=True)
  input_group.add_argument('--input', default=None, help='Input text string.')
  input_group.add_argument(
      '--input_file', default=None, help='Path to input text file.'
  )
  parser.add_argument(
      '--output_file', default=None, help='Path to save cleaned text.'
  )

  args = parser.parse_args()

  if args.input is not None:
    if not args.input.strip():
      print('ERROR: --input cannot be empty.', file=sys.stderr)
      sys.exit(1)
    text = args.input
  else:
    if not args.input_file.strip():
      print('ERROR: --input_file path cannot be empty.', file=sys.stderr)
      sys.exit(1)
    try:
      with open(args.input_file, 'r', encoding='utf-8-sig') as f:
        text = f.read()
    except (OSError, UnicodeDecodeError) as e:
      print(f'ERROR: Failed reading --input_file {args.input_file}: {e}', file=sys.stderr)
      sys.exit(1)
    if not text.strip():
      print('ERROR: --input_file cannot be empty.', file=sys.stderr)
      sys.exit(1)

  if args.output_file is not None and not args.output_file.strip():
    print('ERROR: --output_file path cannot be empty.', file=sys.stderr)
    sys.exit(1)

  if args.language == 'latin':
    cleaned = preprocess_latin(text)
  else:
    cleaned = preprocess_greek(text)

  if len(cleaned) < MIN_LEN:
    print(
        f'WARNING: Text is {len(cleaned)} chars '
        f'(minimum {MIN_LEN}). Pad with dashes (-) to '
        f'reach at least {MIN_LEN} chars.',
        file=sys.stderr,
    )

  marker_errors = validate_restoration_markers(cleaned)
  if marker_errors:
    for err in marker_errors:
      print(f'ERROR: {err}', file=sys.stderr)
    sys.exit(1)

  if args.output_file is not None:
    tmp_path: str | None = None
    try:
      parent = os.path.dirname(os.path.abspath(args.output_file))
      os.makedirs(parent, exist_ok=True)
      with tempfile.NamedTemporaryFile(
          mode='w',
          encoding='utf-8',
          dir=parent,
          prefix=f'{os.path.basename(args.output_file)}.part.',
          delete=False,
      ) as f:
        tmp_path = f.name
        f.write(cleaned)
      os.replace(tmp_path, args.output_file)
      tmp_path = None
    except OSError as e:
      print(
          f'ERROR: Failed writing --output_file {args.output_file}: {e}',
          file=sys.stderr,
      )
      sys.exit(1)
    finally:
      if tmp_path is not None:
        with contextlib.suppress(OSError):
          os.remove(tmp_path)
    print(f'Cleaned text written to {args.output_file}')
    print(f'Length: {len(cleaned)} characters')
  else:
    print(cleaned)
    print(f'\n--- Length: {len(cleaned)} characters ---', file=sys.stderr)


if __name__ == '__main__':
  main()
