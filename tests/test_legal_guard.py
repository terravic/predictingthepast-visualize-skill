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

"""Unit tests for Legal Guard verification and license file creation."""

import os
from run_pipeline import check_and_enforce_legal_guard, _PROJECT_ROOT


def test_check_and_enforce_legal_guard():
  license_file = os.path.join(
      _PROJECT_ROOT, '.licenses', 'predictingthepast-visualize_LICENSE.txt'
  )
  check_and_enforce_legal_guard()
  assert os.path.isfile(license_file)

  with open(license_file, 'r', encoding='utf-8') as f:
    content = f.read()
    assert "License and Terms Accepted:" in content
    assert "Ithaca (Ancient Greek)" in content
    assert "Aeneas (Latin)" in content
    assert "Epigraphic Database Heidelberg" in content
