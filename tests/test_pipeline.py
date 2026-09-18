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

"""End-to-end integration tests for scripts/run_pipeline.py."""

import json
import os
import subprocess
import sys
import pytest


def test_pipeline_mock_latin_e2e(tmp_path, synthetic_latin_text):
  out_dir = str(tmp_path / "latin_run")
  cmd = [
      sys.executable,
      "scripts/run_pipeline.py",
      f"--input={synthetic_latin_text}",
      "--language=latin",
      "--attribute",
      "--restore",
      "--contextualize",
      "--embedding",
      "--mock",
      f"--output_dir={out_dir}",
  ]
  res = subprocess.run(cmd, capture_output=True, text=True)
  assert res.returncode == 0, f"Pipeline failed: {res.stderr}"

  preprocessed_path = os.path.join(out_dir, "preprocessed.txt")
  results_path = os.path.join(out_dir, "results.json")
  dashboard_path = os.path.join(out_dir, "dashboard.html")

  assert os.path.isfile(preprocessed_path)
  assert os.path.isfile(results_path)
  assert os.path.isfile(dashboard_path)

  with open(results_path) as f:
    data = json.load(f)
    assert data.get("attribution") is not None
    assert data.get("restoration") is not None
    assert data.get("contextualize") is not None
    assert data.get("embedding") is not None

  with open(dashboard_path) as f:
    html_content = f.read()
    assert "<!DOCTYPE html>" in html_content
    assert "Predicting The Past" in html_content


def test_pipeline_mock_greek_e2e(tmp_path, synthetic_greek_text):
  out_dir = str(tmp_path / "greek_run")
  cmd = [
      sys.executable,
      "scripts/run_pipeline.py",
      f"--input={synthetic_greek_text}",
      "--language=greek",
      "--attribute",
      "--restore",
      "--contextualize",
      "--mock",
      f"--output_dir={out_dir}",
  ]
  res = subprocess.run(cmd, capture_output=True, text=True)
  assert res.returncode == 0, f"Pipeline failed: {res.stderr}"

  assert os.path.isfile(os.path.join(out_dir, "dashboard.html"))
