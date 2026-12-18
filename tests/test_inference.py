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
import http.client
import io
import json
import os
import subprocess
import sys
import types
import pytest
import run_inference
from run_inference import (
    split_into_windows,
    _year_bin_to_year,
    average_attributions,
    _process_mock,
    _load_region_names,
    _download_model_file,
    _generate_mock_restoration,
    _generate_mock_contextualization,
    _load_resources,
)
from visualize_results import _load_location_coordinates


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


def test_split_into_windows_zero_overlap_preserves_all_chars():
  # 1015 chars with max_len=500, overlap=0.0 previously dropped text[500:515]
  text = "".join(chr(ord("a") + (i % 26)) for i in range(1015))
  unique_slice = "UNIQUEFIFTEEN!!"
  text = text[:500] + unique_slice + text[515:]
  windows = split_into_windows(text, max_len=500, overlap=0.0)
  assert len(windows) == 3
  assert all(25 <= len(w) <= 500 for w in windows)
  assert any(unique_slice in w for w in windows)
  assert windows[-1].endswith(text[-15:])


def test_split_into_windows_invalid_bounds():
  with pytest.raises(ValueError, match="overlap"):
    split_into_windows("a" * 800, max_len=500, overlap=-0.1)
  with pytest.raises(ValueError, match="overlap"):
    split_into_windows("a" * 800, max_len=500, overlap=1.0)
  with pytest.raises(ValueError, match="max_len"):
    split_into_windows("a" * 800, max_len=10, overlap=0.2)


def test_multi_window_mock_refreshes_year_distribution():
  args = argparse.Namespace(
      language="latin",
      attribute=True,
      restore=False,
      contextualize=False,
      embedding=False,
      restore_beam_width=10,
      contextualize_top_k=5,
      contextualize_exclude_test_valid=False,
  )
  w1 = "imperator caesar marcus aurelius antoninus augustus pontifex"
  w2 = "basilia donat in templum martis votum solvit libens merito"
  final_attr, _, _, _ = _process_mock([w1, w2], args)
  assert final_attr is not None
  scores = final_attr["year_scores"]
  dist = final_attr["year_distribution"]
  for i, sc in enumerate(scores):
    yr_key = str(_year_bin_to_year(i))
    assert dist[yr_key] == pytest.approx(sc)


def test_mock_restoration_saliency_no_off_by_one(synthetic_latin_text):
  res = _generate_mock_restoration(synthetic_latin_text, "latin", beam_width=5)
  top_text = res["predictions"][0]["text"]
  sal_entries = res["prediction_saliency"]
  assert len(sal_entries) == len(res["missing"])
  for entry in sal_entries:
    idx = entry["restored_idx"]
    assert entry["text"][idx] == top_text[idx]
    assert entry["text"][idx] != "?"


def test_mock_contextualization_regions_and_exclude_test_valid():
  coords = _load_location_coordinates()
  for lang in ("latin", "greek"):
    region_names = _load_region_names(lang)
    ctx = _generate_mock_contextualization(
        "sample text for region validation check",
        lang,
        region_names,
        top_k=10,
        exclude_test_valid=False,
    )
    for lid, lname in zip(ctx["location_ids"], ctx["location_names"]):
      assert 0 <= lid < len(region_names)
      assert region_names[lid] == lname
      assert lname in coords or lname.lower() in coords

  # exclude_test_valid filters before slicing top_k
  latin_regions = _load_region_names("latin")
  ctx_filtered = _generate_mock_contextualization(
      "sample text",
      "latin",
      latin_regions,
      top_k=5,
      exclude_test_valid=True,
  )
  assert len(ctx_filtered["ids"]) == 5


def test_download_model_file_atomic_and_cleanup(tmp_path, monkeypatch):
  dest = tmp_path / "model.pkl"

  # Simulate mid-stream IncompleteRead failure: must clean up temp file & exit 1
  class BrokenResponse:
    def __init__(self):
      self.calls = 0

    def read(self, _n):
      self.calls += 1
      if self.calls == 1:
        return b"partial-bytes"
      raise http.client.IncompleteRead(b"partial-bytes")

    def __enter__(self):
      return self

    def __exit__(self, *_):
      return False

  monkeypatch.setattr(
      run_inference.urllib.request, "urlopen", lambda _u, timeout=60: BrokenResponse()
  )
  with pytest.raises(SystemExit) as exc:
    _download_model_file("https://example.invalid/model.pkl", str(dest))
  assert exc.value.code == 1
  assert not dest.exists()
  assert list(tmp_path.glob("*.part.*")) == []

  # Simulate silent premature EOF before Content-Length: must NOT poison cache
  class TruncatedResponse:
    headers = {"Content-Length": "100"}

    def __init__(self):
      self._buf = io.BytesIO(b"only5")

    def read(self, n=-1):
      return self._buf.read(n)

    def __enter__(self):
      return self

    def __exit__(self, *_):
      return False

  monkeypatch.setattr(
      run_inference.urllib.request, "urlopen", lambda _u, timeout=60: TruncatedResponse()
  )
  with pytest.raises(SystemExit) as exc_trunc:
    _download_model_file("https://example.invalid/model.pkl", str(dest))
  assert exc_trunc.value.code == 1
  assert not dest.exists()
  assert list(tmp_path.glob("*.part.*")) == []

  # Simulate unwritable parent directory (parent is a file): fails closed with exit 1
  blocking = tmp_path / "blocker"
  blocking.write_text("x", encoding="utf-8")
  with pytest.raises(SystemExit) as exc_mkdir:
    _download_model_file("https://example.invalid/model.pkl", str(blocking / "sub" / "m.pkl"))
  assert exc_mkdir.value.code == 1

  # Simulate TimeoutError: caught cleanly, exits 1
  def raise_timeout(_u, timeout=60):
    raise TimeoutError("timed out")

  monkeypatch.setattr(run_inference.urllib.request, "urlopen", raise_timeout)
  with pytest.raises(SystemExit) as exc2:
    _download_model_file("https://example.invalid/model.pkl", str(dest))
  assert exc2.value.code == 1
  assert not dest.exists()

  # Simulate successful download to a bare filename (empty dirname)
  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(
      run_inference.urllib.request,
      "urlopen",
      lambda _u, timeout=60: io.BytesIO(b"complete-model-payload"),
  )
  _download_model_file("https://example.invalid/bare.pkl", "bare.pkl")
  assert (tmp_path / "bare.pkl").read_bytes() == b"complete-model-payload"
  assert list(tmp_path.glob("*.part.*")) == []


def test_load_resources_skips_dataset_without_contextualize(tmp_path, monkeypatch):
  downloaded = []
  loaded_dataset = []
  loaded_retrieval = []

  fake_inference = types.SimpleNamespace(
      load_dataset=lambda p: loaded_dataset.append(p),
      load_retrieval=lambda p: loaded_retrieval.append(p),
  )
  fake_eval = types.SimpleNamespace(inference=fake_inference)
  fake_pkg = types.SimpleNamespace(eval=fake_eval)
  monkeypatch.setitem(sys.modules, "predictingthepast", fake_pkg)
  monkeypatch.setitem(sys.modules, "predictingthepast.eval", fake_eval)
  monkeypatch.setitem(sys.modules, "predictingthepast.eval.inference", fake_inference)

  def fake_download(url, dest_path):
    downloaded.append(os.path.basename(dest_path))
    with open(dest_path, "wb") as f:
      f.write(b"ckpt")

  monkeypatch.setattr(run_inference, "_download_model_file", fake_download)
  monkeypatch.setattr(
      run_inference,
      "_load_checkpoint",
      lambda path, lang: ({"vocab_char_size": 32}, {}, object(), {}, lambda *a: None),
  )

  args = argparse.Namespace(
      language="latin",
      models_dir=str(tmp_path),
      contextualize=False,
  )
  _, _, _, _, _, dataset, retrieval = _load_resources(args)
  assert downloaded == [run_inference._LATIN_FILES["checkpoint"]]
  assert loaded_dataset == []
  assert loaded_retrieval == []
  assert dataset is None
  assert retrieval is None


def test_live_mode_contextualize_none_and_windowed_embedding(
    tmp_path, monkeypatch, synthetic_long_latin_text
):
  out_json = tmp_path / "live_out.json"
  emb_inputs = []

  monkeypatch.setattr(
      run_inference,
      "_load_resources",
      lambda args: ({"vocab_char_size": 32}, {}, object(), {}, object(), None, None),
  )
  monkeypatch.setattr(
      run_inference,
      "_process_windows",
      lambda **kw: (
          [{"locations": [{"location_id": 0, "score": 1.0}], "year_scores": [1.0]}]
          * len(kw["windows"]),
          [None] * len(kw["windows"]),
          [None] * len(kw["windows"]),
      ),
  )

  def fake_gen_emb(*, text, forward, params, alphabet):
    emb_inputs.append(text)
    return [0.1, 0.2]

  monkeypatch.setattr(run_inference, "generate_embedding", fake_gen_emb)
  monkeypatch.setattr(
      sys,
      "argv",
      [
          "run_inference.py",
          "--language=latin",
          f"--input={synthetic_long_latin_text}",
          "--attribute",
          "--embedding",
          f"--output_json={out_json}",
      ],
  )
  run_inference.main()

  data = json.loads(out_json.read_text(encoding="utf-8"))
  assert data["contextualize"] is None
  assert len(emb_inputs) == 1
  assert len(emb_inputs[0]) <= run_inference._MAX_LEN


def test_enrich_attribution_handles_null_location_id():
  attr = {
      "locations": [
          {"location_id": None, "score": 0.6},
          {"location_id": 0, "score": 0.4},
      ],
      "year_scores": [0.5, 0.5],
  }
  enriched = run_inference._enrich_attribution(attr, ["Roma"])
  assert enriched is not None
  assert "location_name" not in enriched["locations"][0]
  assert enriched["locations"][1]["location_name"] == "Roma"


def test_inference_cli_fail_closed_flags(tmp_path, project_root):
  script = os.path.join(project_root, "scripts", "run_inference.py")
  base = [
      sys.executable,
      script,
      "--language=latin",
      "--attribute",
      "--mock",
  ]
  empty_file = tmp_path / "empty.txt"
  empty_file.write_text("   \n", encoding="utf-8")
  bad_cases = [
      ["--input="],
      [f"--input_file={empty_file}"],
      [f"--input_file={tmp_path / 'missing.txt'}"],
      ["--input=primurudem basilia donat in templum martis", "--output_json="],
      ["--input=primurudem basilia donat in templum martis", "--models_dir="],
      ["--input=primurudem basilia donat in templum martis", "--models_dir=   "],
      [
          "--input=primurudem basilia donat in templum martis",
          "--window_overlap=1.0",
      ],
      [
          "--input=primurudem basilia donat in templum martis",
          "--window_overlap=-0.2",
      ],
      [
          "--input=primurudem basilia donat in templum martis",
          "--restore_beam_width=0",
      ],
      [
          "--input=primurudem basilia donat in templum martis",
          "--restore_temperature=nan",
      ],
      [
          "--input=primurudem basilia donat in templum martis",
          "--restore_temperature=inf",
      ],
      [
          "--input=primurudem basilia donat in templum martis",
          "--contextualize_top_k=-1",
      ],
  ]
  for extra in bad_cases:
    res = subprocess.run(
        base + extra, capture_output=True, text=True, encoding="utf-8"
    )
    assert res.returncode == 1, f"Expected exit 1 for {extra}, got {res.returncode}"
    assert "ERROR:" in res.stderr

  # Non-existent parent directory for --output_json is created atomically
  nested_json = tmp_path / "nested" / "results.json"
  res_ok = subprocess.run(
      base
      + [
          "--input=primurudem basilia donat in templum martis",
          f"--output_json={nested_json}",
      ],
      capture_output=True,
      text=True,
      encoding="utf-8",
  )
  assert res_ok.returncode == 0, res_ok.stderr
  assert json.loads(nested_json.read_text(encoding="utf-8"))["num_windows"] == 1
