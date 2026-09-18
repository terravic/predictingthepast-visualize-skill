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

"""Unit tests for scripts/run_inference.py."""

import argparse
import pytest
from run_inference import (
    split_into_windows,
    _year_bin_to_year,
    average_attributions,
    _process_mock,
    _load_region_names,
)


def test_year_bin_conversion():
  # Bin 0 corresponds to midpoint of [-800, -790] -> -795
  assert _year_bin_to_year(0) == -795
  # Bin 159 corresponds to midpoint of [790, 800] -> 795
  assert _year_bin_to_year(159) == 795


def test_split_into_windows_short():
  text = "short inscription under limit"
  windows = split_into_windows(text, max_len=750)
  assert len(windows) == 1
  assert windows[0] == text


def test_split_into_windows_long(synthetic_long_latin_text):
  windows = split_into_windows(synthetic_long_latin_text, max_len=500, overlap=0.33)
  assert len(windows) > 1
  for w in windows:
    assert len(w) <= 500
    assert len(w) >= 25


def test_region_loading():
  latin_regions = _load_region_names('latin')
  assert len(latin_regions) > 0
  assert 'Roma' in latin_regions or 'Britannia' in latin_regions

  greek_regions = _load_region_names('greek')
  assert len(greek_regions) > 0
  assert 'Attica' in greek_regions or 'Ionia' in greek_regions


def test_mock_inference_latin(synthetic_latin_text):
  args = argparse.Namespace(
      language='latin',
      attribute=True,
      restore=True,
      contextualize=True,
      embedding=True,
      restore_beam_width=10,
      contextualize_top_k=5,
      contextualize_exclude_test_valid=False,
  )
  final_attr, final_restore, final_ctx, embedding = _process_mock(
      [synthetic_latin_text], args
  )

  # Check attribution
  assert final_attr is not None
  assert len(final_attr['locations']) == 10
  assert len(final_attr['year_scores']) == 160
  assert len(final_attr['date_saliency']) == len(synthetic_latin_text)
  assert final_attr['top_year'] is not None

  # Check restoration
  assert final_restore is not None
  assert len(final_restore) == 1
  assert len(final_restore[0]['predictions']) == 10
  assert len(final_restore[0]['missing']) == 10

  # Check contextualize
  assert final_ctx is not None
  assert len(final_ctx) == 1
  assert len(final_ctx[0]['ids']) == 5

  # Check embedding
  assert embedding is not None
  assert len(embedding) == 384


def test_mock_inference_greek(synthetic_greek_text):
  args = argparse.Namespace(
      language='greek',
      attribute=True,
      restore=True,
      contextualize=True,
      embedding=False,
      restore_beam_width=10,
      contextualize_top_k=5,
      contextualize_exclude_test_valid=False,
  )
  final_attr, final_restore, final_ctx, embedding = _process_mock(
      [synthetic_greek_text], args
  )

  assert final_attr is not None
  assert len(final_attr['locations']) == 10
  assert final_restore is not None
  assert final_ctx is not None
  assert embedding is None


def test_average_attributions():
  attr1 = {
      'year_scores': [0.1, 0.3],
      'locations': [{'location_id': 1, 'score': 0.8}],
  }
  attr2 = {
      'year_scores': [0.3, 0.5],
      'locations': [{'location_id': 1, 'score': 0.4}],
  }
  averaged = average_attributions([attr1, attr2])
  assert averaged is not None
  assert averaged['year_scores'] == pytest.approx([0.2, 0.4])
  assert averaged['locations'][0]['score'] == pytest.approx(0.6)
