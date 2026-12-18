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
import run_pipeline


def _clean_env() -> dict[str, str]:
  return {
      k: v for k, v in os.environ.items() if k.upper() != "GOOGLE_MAPS_API_KEY"
  }


def test_pipeline_mock_latin_e2e(tmp_path, project_root, synthetic_latin_text):
  out_dir = str(tmp_path / "latin_run")
  cmd = [
      sys.executable,
      os.path.join(project_root, "scripts", "run_pipeline.py"),
      f"--input={synthetic_latin_text}",
      "--language=latin",
      "--attribute",
      "--restore",
      "--contextualize",
      "--embedding",
      "--mock",
      f"--output_dir={out_dir}",
  ]
  res = subprocess.run(
      cmd,
      cwd=tmp_path,
      env=_clean_env(),
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res.returncode == 0, f"Pipeline failed: {res.stderr}"

  preprocessed_path = os.path.join(out_dir, "preprocessed.txt")
  results_path = os.path.join(out_dir, "results.json")
  dashboard_path = os.path.join(out_dir, "dashboard.html")

  assert os.path.isfile(preprocessed_path)
  assert os.path.isfile(results_path)
  assert os.path.isfile(dashboard_path)

  with open(results_path, encoding="utf-8") as f:
    data = json.load(f)
    assert data.get("attribution") is not None
    assert data.get("restoration") is not None
    assert data.get("contextualize") is not None
    assert data.get("embedding") is not None

  with open(dashboard_path, encoding="utf-8") as f:
    html_content = f.read()
    assert "<!DOCTYPE html>" in html_content
    assert "Predicting The Past" in html_content
    assert "maps.googleapis.com" not in html_content


def test_pipeline_mock_greek_e2e(tmp_path, project_root, synthetic_greek_text):
  out_dir = str(tmp_path / "greek_run")
  cmd = [
      sys.executable,
      os.path.join(project_root, "scripts", "run_pipeline.py"),
      f"--input={synthetic_greek_text}",
      "--language=greek",
      "--attribute",
      "--restore",
      "--contextualize",
      "--mock",
      f"--output_dir={out_dir}",
  ]
  res = subprocess.run(
      cmd,
      cwd=tmp_path,
      env=_clean_env(),
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res.returncode == 0, f"Pipeline failed: {res.stderr}"

  assert os.path.isfile(os.path.join(out_dir, "dashboard.html"))


def test_pipeline_fail_closed_flags_and_artifact_dir(
    tmp_path, project_root, synthetic_latin_text
):
  script = os.path.join(project_root, "scripts", "run_pipeline.py")

  # Empty --input fails closed
  res_empty_in = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          "--input=",
          "--mock",
          f"--output_dir={tmp_path / 'out1'}",
      ],
      cwd=tmp_path,
      env=_clean_env(),
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_empty_in.returncode == 1
  assert "ERROR:" in res_empty_in.stderr

  # Empty --output_dir fails closed
  res_empty_out = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          f"--input={synthetic_latin_text}",
          "--mock",
          "--output_dir=",
      ],
      cwd=tmp_path,
      env=_clean_env(),
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_empty_out.returncode == 1
  assert "ERROR:" in res_empty_out.stderr

  # Explicit empty/whitespace --artifact_dir and --models_dir fail closed
  for bad_flag in ("--artifact_dir=", "--artifact_dir=   ", "--models_dir=", "--models_dir=   "):
    res_bad_flag = subprocess.run(
        [
            sys.executable,
            script,
            "--language=latin",
            f"--input={synthetic_latin_text}",
            "--attribute",
            "--mock",
            f"--output_dir={tmp_path / 'out_flag'}",
            bad_flag,
        ],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res_bad_flag.returncode == 1, f"Expected exit 1 for {bad_flag}"
    assert "ERROR:" in res_bad_flag.stderr

  # Same --artifact_dir == --output_dir succeeds without SameFileError
  same_dir = str(tmp_path / "same_dir")
  res_same = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          f"--input={synthetic_latin_text}",
          "--attribute",
          "--mock",
          f"--output_dir={same_dir}",
          f"--artifact_dir={same_dir}",
      ],
      cwd=tmp_path,
      env=_clean_env(),
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_same.returncode == 0, res_same.stderr

  # Unwritable --artifact_dir (parent is a regular file) fails closed
  blocking_file = tmp_path / "not_a_dir"
  blocking_file.write_text("x", encoding="utf-8")
  res_bad_art = subprocess.run(
      [
          sys.executable,
          script,
          "--language=latin",
          f"--input={synthetic_latin_text}",
          "--attribute",
          "--mock",
          f"--output_dir={tmp_path / 'out2'}",
          f"--artifact_dir={blocking_file / 'sub'}",
      ],
      cwd=tmp_path,
      env=_clean_env(),
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_bad_art.returncode == 1
  assert "ERROR:" in res_bad_art.stderr


def test_pipeline_passes_gmaps_key_via_env_not_argv(
    tmp_path, monkeypatch, synthetic_latin_text
):
  monkeypatch.chdir(tmp_path)
  out_dir = str(tmp_path / "gmaps_run")
  secret_key = "AIzaSecretTestKey987"
  recorded_calls = []

  real_run_command = run_pipeline.run_command

  def spy_run_command(cmd, description, env=None):
    recorded_calls.append((list(cmd), description, env))
    real_run_command(cmd, description, env=env)

  monkeypatch.setattr(run_pipeline, "run_command", spy_run_command)
  monkeypatch.setattr(
      sys,
      "argv",
      [
          "run_pipeline.py",
          f"--input={synthetic_latin_text}",
          "--language=latin",
          "--attribute",
          "--mock",
          f"--output_dir={out_dir}",
          f"--google_maps_api_key={secret_key}",
      ],
  )
  run_pipeline.main()

  viz_calls = [c for c in recorded_calls if "visualize_results.py" in " ".join(c[0])]
  assert len(viz_calls) == 1
  viz_cmd, _, viz_env = viz_calls[0]
  assert all(secret_key not in arg for arg in viz_cmd)
  assert viz_env is not None and viz_env.get("GOOGLE_MAPS_API_KEY") == secret_key

  dashboard = (tmp_path / "gmaps_run" / "dashboard.html").read_text(encoding="utf-8")
  assert f"key={secret_key}" in dashboard
  assert "window.initGoogleMap" in dashboard
