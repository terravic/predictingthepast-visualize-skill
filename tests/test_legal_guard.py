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
from run_pipeline import check_and_enforce_legal_guard


def test_check_and_enforce_legal_guard_first_and_second_run(
    tmp_path, monkeypatch, capsys
):
  monkeypatch.chdir(tmp_path)
  license_file = (
      tmp_path / '.licenses' / 'predictingthepast-visualize_LICENSE.txt'
  )
  assert not license_file.exists()

  # First run: emits notice to stderr and records acceptance file in CWD.
  check_and_enforce_legal_guard()
  first_err = capsys.readouterr().err
  assert "LICENSE & CITATION NOTICE" in first_err
  assert license_file.is_file()

  content = license_file.read_text(encoding='utf-8')
  assert "License and Terms Accepted:" in content
  assert "Ithaca (Ancient Greek)" in content
  assert "Aeneas (Latin)" in content
  assert "Epigraphic Database Heidelberg" in content

  # Second run: idempotent, does not re-emit notice or overwrite timestamp.
  check_and_enforce_legal_guard()
  second_err = capsys.readouterr().err
  assert second_err == ""
  assert license_file.read_text(encoding='utf-8') == content
