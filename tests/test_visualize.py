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

"""Unit tests for scripts/visualize_results.py."""

import json
import os
import pathlib
import re
import subprocess
import sys
from visualize_results import (
    bce_ce,
    _load_location_coordinates,
    _load_proper_names,
    detect_proper_names_in_text,
    detect_epigraphic_entities,
    project_embedding_2d,
    generate_epidoc_xml,
    generate_latex_apparatus,
    generate_bibtex,
    render_stone_simulator,
    render_bivariate_saliency_matrix,
    render_contextualization_section,
    render_embedding_projection_section,
    render_map_section,
    build_html,
)


def test_bce_ce():
  assert bce_ce(-330) == "330 BCE"
  assert bce_ce(250) == "250 CE"
  assert bce_ce(None) == ""


def test_load_location_coordinates():
  coords = _load_location_coordinates()
  assert len(coords) > 0
  assert 'roma' in coords or 'Roma' in coords or 'attica' in coords or 'Attica' in coords


def test_load_proper_names():
  names = _load_proper_names()
  assert len(names) > 1000
  assert 'basilia' in names or 'martis' in names or 'antoninus' in names


def test_detect_proper_names():
  proper_names = {'basilia', 'martis', 'antoninus'}
  text = "primurudem basilia donat in templum martis"
  detected = detect_proper_names_in_text(text, proper_names)
  assert 'basilia' in detected
  assert 'martis' in detected


def test_detect_epigraphic_entities_greek_and_latin():
  proper_names = {'basilia', 'martis'}
  
  # Latin with consular / sacred terms and proper name
  latin_text = "imperatori caesari augusto basilia votum solvit libens merito"
  latin_entities = detect_epigraphic_entities(latin_text, proper_names)
  words_found = {e['word'] for e in latin_entities}
  assert 'imperatori' in words_found
  assert 'augusto' in words_found
  assert 'basilia' in words_found
  assert 'votum' in words_found

  # Greek with civic magistracies and deity dedication
  greek_text = "αγαθηι τυχηι εδοξεν τηι βουληι και τωι δημωι αρχοντος απολλωνι"
  greek_entities = detect_epigraphic_entities(greek_text, proper_names)
  greek_words_found = {e['word'] for e in greek_entities}
  assert 'αγαθηι' in greek_words_found
  assert 'εδοξεν' in greek_words_found
  assert 'βουληι' in greek_words_found
  assert 'αρχοντος' in greek_words_found
  assert 'απολλωνι' in greek_words_found


def test_project_embedding_2d():
  # Zero / Empty
  assert project_embedding_2d([]) == (0.0, 0.0)
  assert project_embedding_2d(None) == (0.0, 0.0)

  # Standard 384-d float vector
  emb = [0.05 * (i % 7 - 3) for i in range(384)]
  x, y = project_embedding_2d(emb)
  assert -90.0 <= x <= 90.0
  assert -90.0 <= y <= 90.0
  assert isinstance(x, float)
  assert isinstance(y, float)


def test_generate_epidoc_xml():
  mock_data = {
      "attribution": {
          "locations": [{"location_name": "Roma", "score": 0.85}],
          "top_year": 225
      },
      "restoration": [{
          "input_text": "primurudem basilia donat in ??????????rtis",
          "top_prediction": "primurudem basilia donat in templum martis",
          "missing": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37],
          "predictions": [{"score": 0.92}]
      }]
  }
  xml = generate_epidoc_xml(mock_data)
  assert "<?xml version=\"1.0\" encoding=\"UTF-8\"?>" in xml
  assert "<TEI xmlns=\"http://www.tei-c.org/ns/1.0\">" in xml
  assert "<supplied reason=\"lost\">templum ma</supplied>" in xml
  assert "Roma" in xml
  assert "225 CE" in xml
  assert "<div type=\"apparatus\">" in xml


def test_generate_latex_apparatus():
  mock_data = {
      "attribution": {
          "locations": [{"location_name": "Roma", "score": 0.85}],
          "top_year": 225,
          "weighted_average_year": 230
      },
      "restoration": [{
          "input_text": "primurudem basilia donat in ??????????rtis",
          "top_prediction": "primurudem basilia donat in templum martis",
          "predictions": [{"score": 0.92}]
      }]
  }
  latex = generate_latex_apparatus(mock_data)
  assert "\\textsc{PRIMURUDEM BASILIA DONAT IN TEMPLUM MARTIS}" in latex
  assert "Roma" in latex
  assert "225 CE" in latex
  assert "\\item[Provenance:]" in latex


def test_generate_bibtex():
  bibtex = generate_bibtex()
  assert "@article{assael2025aeneas" in bibtex
  assert "@article{assael2022ithaca" in bibtex
  assert "Contextualizing ancient texts with generative neural networks" in bibtex
  assert "Restoring and attributing ancient texts using deep neural networks" in bibtex


def test_render_stone_simulator():
  stone_html = render_stone_simulator(
      "primurudem basilia donat in templum martis",
      "primurudem basilia donat in ??????????rtis",
      [28, 29, 30, 31, 32, 33, 34, 35, 36, 37]
  )
  assert "epigraphicStone" in stone_html
  assert "stone-restored" in stone_html
  assert "stone-preserved" in stone_html
  assert "lightAngle" in stone_html
  assert "materialSelect" in stone_html
  assert "mat-limestone" in stone_html
  assert "rubricToggle" in stone_html


def test_render_bivariate_saliency_matrix():
  attr = {
      "input_text": "primurudem basilia donat in ??????????rtis",
      "date_saliency": [0.05] * 42,
      "location_saliency": [0.08] * 42
  }
  sal_html = render_bivariate_saliency_matrix(attr)
  assert "Bivariate Linguistic Saliency Comparator" in sal_html
  assert "badge-date" in sal_html
  assert "badge-loc" in sal_html
  assert "Dominant Attention Delta Mode" in sal_html


def test_render_embedding_projection_section():
  emb = [0.01] * 384
  emb_html = render_embedding_projection_section(emb)
  assert "2D Semantic Embedding Space Projection (PCA)" in emb_html
  assert "embeddingCanvas" in emb_html
  assert "Semantic Genre Proximity" in emb_html
  assert "Imperial Edicts & Rescripts" in emb_html


def test_render_map_section_geodesic_and_epoch():
  attr = {
      "locations": [{"location_id": 38, "location_name": "Roma", "score": 0.75}],
      "top_year": 225
  }
  ctx = [{
      "ids": ["HD000012"],
      "location_names": ["Britannia"],
      "date_min": [100],
      "date_max": [200]
  }]
  map_html = render_map_section(attr, ctx)
  assert "4D Geographical Provenance &amp; Geodesic Network Map" in map_html
  assert "epoch-filter-bar" in map_html
  assert "setEpochFilter" in map_html
  assert "createCurvePoints" in map_html


def test_build_html_dashboard_default_osm():
  mock_data = {
      "attribution": {
          "input_text": "primurudem basilia donat in ??????????rtis",
          "locations": [
              {"location_id": 38, "location_name": "Roma", "score": 0.65},
              {"location_id": 17, "location_name": "Britannia", "score": 0.35}
          ],
          "year_scores": [0.01] * 160,
          "year_distribution": {"225": 0.5, "235": 0.5},
          "date_saliency": [0.1] * 42,
          "location_saliency": [0.1] * 42,
          "top_year": 225,
          "weighted_average_year": 230
      },
      "restoration": [
          {
              "input_text": "primurudem basilia donat in ??????????rtis",
              "top_prediction": "primurudem basilia donat in templum martis",
              "missing": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37],
              "predictions": [
                  {"text": "primurudem basilia donat in templum martis", "restored": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37], "score": 0.85}
              ],
              "prediction_saliency": [
                  {"text": "primurudem basilia donat in -?????????rtis", "restored_idx": 28, "saliency": [0.1] * 42}
              ]
          }
      ],
      "contextualize": [
          {
              "ids": ["HD000012"],
              "ids_alt": [{"TMid": "199228"}],
              "text": ["Primurudem Basilia donat in templum Martis"],
              "location_ids": [17],
              "location_names": ["Britannia"],
              "date_min": [301],
              "date_max": [400],
              "partner_link": ["https://edh.ub.uni-heidelberg.de/edh/inschrift/HD000012"],
              "score": [0.985]
          }
      ],
      "embedding": [0.01] * 384,
      "num_windows": 1
  }

  html_out = build_html(mock_data)
  assert "<!DOCTYPE html>" in html_out
  assert "themeSelector" in html_out
  assert "themeBtnLight" in html_out
  assert "themeBtnDark" in html_out
  assert "themeBtnSystem" in html_out
  assert "themeToggle" not in html_out
  assert "svgMapFallback" in html_out  # Offline SVG fallback present
  assert "Leaflet" in html_out or "leaflet" in html_out
  assert "arcgisonline.com" in html_out
  assert "cartocdn.com" not in html_out
  assert "tile.openstreetmap.org" not in html_out
  assert "chronoCanvas" in html_out
  assert "Bivariate Linguistic Saliency Comparator" in html_out
  assert "2D Semantic Embedding Space Projection (PCA)" in html_out
  assert "Scholarly Export Suite" in html_out
  assert "exportModal" in html_out
  assert "HD000012" in html_out
  assert "Assael" in html_out
  assert "Nature" in html_out
  assert "Probabilistic Prediction Disclaimer" in html_out


def test_build_html_dashboard_gmaps():
  mock_data = {
      "attribution": {
          "input_text": "primurudem basilia donat in ??????????rtis",
          "locations": [{"location_id": 38, "location_name": "Roma", "score": 0.65}],
          "year_scores": [0.01] * 160,
          "year_distribution": {"225": 0.5},
          "top_year": 225,
          "weighted_average_year": 225
      },
      "num_windows": 1
  }

  html_out = build_html(mock_data, google_maps_api_key="AIzaMockKey123")
  assert "maps.googleapis.com/maps/api/js?key=AIzaMockKey123&callback=initGoogleMap" in html_out
  assert "Google Maps API (GCP Project Authenticated)" in html_out
  assert "window.initGoogleMap = function()" in html_out
  assert "window.gm_authFailure = showSvgMapFallback" in html_out
  assert "renderGoogleMarkersAndArcs();" in html_out
  # External async Google Maps tag must appear after callback & fallback definitions.
  gmaps_tag_idx = html_out.index('src="https://maps.googleapis.com/maps/api/js?')
  assert html_out.index("window.initGoogleMap = function()") < gmaps_tag_idx
  assert html_out.index("window.gm_authFailure = showSvgMapFallback") < gmaps_tag_idx
  assert html_out.index("window.showSvgMapFallback = showSvgMapFallback") < gmaps_tag_idx


def test_null_location_name_in_attribution_renders_without_crash():
  data = {
      "attribution": {
          "input_text": "primurudem basilia donat in templum martis",
          "locations": [
              {"location_id": 999, "location_name": None, "score": 0.75},
              {"location_id": 53, "location_name": "Roma", "score": 0.25},
          ],
          "year_scores": [0.5],
          "year_distribution": {"225": 0.5},
          "top_year": 225,
          "weighted_average_year": 225,
      },
      "num_windows": 2,
  }
  xml = generate_epidoc_xml(data)
  assert "Predicted Provenance: Unknown Provenance" in xml
  assert "Predicted Provenance: None" not in xml
  latex = generate_latex_apparatus(data)
  assert "Unknown Provenance" in latex
  assert "Provenance:] None" not in latex
  html_out = build_html(data)
  assert "<strong>Region 999</strong>" in html_out
  assert "<strong>Roma</strong>" in html_out


def test_gmaps_key_url_encoded():
  mock_data = {
      "attribution": {
          "input_text": "primurudem basilia donat in templum martis",
          "locations": [{"location_id": 53, "location_name": "Roma", "score": 0.65}],
          "top_year": 225,
      },
      "num_windows": 1,
  }
  html_out = build_html(mock_data, google_maps_api_key="AIzaKey&callback=evil#frag")
  assert "key=AIzaKey%26callback%3Devil%23frag&callback=initGoogleMap" in html_out
  assert "&callback=evil" not in html_out


def test_xss_and_script_breakout_protection():
  evil = "</script><script>alert(1)</script>"
  mock_data = {
      "attribution": {
          "input_text": evil,
          "locations": [{"location_id": 53, "location_name": "Roma", "score": 0.7}],
          "year_scores": [0.5],
          "year_distribution": {"225": 0.5},
          "top_year": "225;alert(9)",
          "weighted_average_year": "bad",
      },
      "contextualize": [
          {
              "ids": [evil],
              "ids_alt": [
                  {
                      "TMid": '1" onclick="alert(3)',
                      "<img src=x>": "<b>bad</b>",
                  }
              ],
              "text": [evil],
              "location_ids": [53],
              "location_names": ["Roma"],
              "date_min": [100],
              "date_max": [200],
              "partner_link": ["javascript:alert(2)"],
              "score": [0.9],
          }
      ],
      "num_windows": 1,
  }
  html_out = build_html(mock_data)
  assert "</script><script>alert(1)</script>" not in html_out
  assert "\\u003c/script\\u003e\\u003cscript\\u003ealert(1)\\u003c/script\\u003e" in html_out
  assert 'href="javascript:alert(2)"' not in html_out
  assert "View Inscription Record" not in html_out
  assert 'onclick="alert(3)"' not in html_out
  assert "https://www.trismegistos.org/text/1%22%20onclick%3D%22alert%283%29" in html_out
  assert "&lt;img src=x&gt;: &lt;b&gt;bad&lt;/b&gt;" in html_out
  assert "escapeHtml(m.name)" in html_out
  assert "var topYear = 0;" in html_out
  assert "var avgYear = 0;" in html_out


def test_multi_window_none_guards():
  data = {
      "attribution": None,
      "restoration": [
          None,
          {
              "input_text": "primurudem basilia donat in ??????????rtis",
              "top_prediction": "primurudem basilia donat in templum martis",
              "missing": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37],
              "predictions": [
                  {
                      "text": "primurudem basilia donat in templum martis",
                      "restored": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37],
                      "score": 0.9,
                  }
              ],
          },
      ],
      "contextualize": [None],
      "num_windows": 2,
  }
  xml = generate_epidoc_xml(data)
  assert "<supplied reason=\"lost\">templum ma</supplied>" in xml
  latex = generate_latex_apparatus(data)
  assert "TEMPLUM MARTIS" in latex
  assert render_contextualization_section([None]) == ""
  assert render_map_section(None, [None]) == ""

  html_out = build_html(data)
  assert "Epigraphic Parallels" not in html_out
  assert "epigraphicStone" in html_out


def test_variable_length_hash_gap_uses_restored_indices():
  # Input has single '#' at index 28, but top_prediction restores 10 chars [28..37]
  data = {
      "attribution": {
          "locations": [{"location_name": "Roma", "score": 0.8}],
          "top_year": 200,
      },
      "restoration": [
          {
              "input_text": "primurudem basilia donat in #rtis",
              "top_prediction": "primurudem basilia donat in templum martis",
              "missing": [28],
              "predictions": [
                  {
                      "text": "primurudem basilia donat in templum martis",
                      "restored": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37],
                      "score": 0.91,
                  }
              ],
          }
      ],
      "num_windows": 1,
  }
  xml = generate_epidoc_xml(data)
  assert "<supplied reason=\"lost\">templum ma</supplied>" in xml
  html_out = build_html(data)
  assert html_out.count('class="stone-char stone-restored"') == 10


def test_latex_escaping_and_clipboard_and_event_handlers():
  data = {
      "attribution": {
          "locations": [{"location_name": "Roma & Latium_100%", "score": 0.85}],
          "top_year": 225,
          "weighted_average_year": 230,
      },
      "restoration": [
          {
              "input_text": "donat in #rtis_test {a}\\b",
              "top_prediction": "donat in templum_martis",
              "missing": [9],
              "predictions": [
                  {
                      "text": "donat in templum_martis",
                      "restored": [9, 10, 11],
                      "score": 0.9,
                  }
              ],
          }
      ],
      "num_windows": 1,
  }
  latex = generate_latex_apparatus(data)
  assert r"donat in \#rtis\_test \{a\}\textbackslash{}b" in latex
  assert r"Roma \& Latium\_100\%" in latex

  html_out = build_html(data)
  assert "if (navigator.clipboard && navigator.clipboard.writeText)" in html_out
  assert "fallbackCopy(" in html_out
  assert "onclick=\"setEpochFilter(this," in html_out
  assert "onclick=\"switchExportTab(this," in html_out
  assert "event.currentTarget" not in html_out


def test_dark_theme_tiles_not_double_inverted_and_word_boundary_saliency():
  attr = {
      "input_text": "art martis",
      # "art" (0..2) has low date saliency 0.10; "martis" (4..9) has high 0.90
      "date_saliency": [0.10, 0.10, 0.10, 0.0, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90],
      "location_saliency": [0.10] * 10,
      "locations": [{"location_id": 53, "location_name": "Roma", "score": 0.8}],
      "top_year": 200,
  }
  sal_html = render_bivariate_saliency_matrix(attr)
  assert "Art (0.10)" in sal_html
  assert "Art (0.50)" not in sal_html
  assert "Martis (0.90)" in sal_html

  html_out = build_html({"attribution": attr, "num_windows": 1})
  assert "body.dark-theme .leaflet-tile" not in html_out
  assert ':root[data-theme="dark"] .leaflet-tile' not in html_out


def test_theme_selector_icon_only_three_way(project_root):
  html_out = build_html({"num_windows": 1})

  # Anti-FOUC init in <head> before </head>
  head_match = re.search(r"<head>(.*?)</head>", html_out, re.S)
  assert head_match is not None
  head_html = head_match.group(1)
  assert "localStorage.getItem(storageKey)" in head_html
  assert "prefers-color-scheme: dark" in head_html
  assert "document.documentElement.setAttribute('data-theme', effective)" in head_html

  # CSS must scope [data-theme="dark"] to :root so button[data-theme="dark"] never matches
  style_match = re.search(r"<style>(.*?)</style>", html_out, re.S)
  assert style_match is not None
  css = style_match.group(1)
  assert ':root[data-theme="dark"]' in css
  assert not re.search(r'(?<!:root)\[data-theme="(?:dark|light)"\]', css)

  # Check generated HTML and all committed dashboard HTML files
  targets = [
      ("generated", html_out),
      ("dashboard.html", pathlib.Path(project_root, "dashboard.html").read_text(encoding="utf-8")),
      ("results/dashboard.html", pathlib.Path(project_root, "results", "dashboard.html").read_text(encoding="utf-8")),
  ]
  for label, doc in targets:
    selector_match = re.search(
        r'<div id="themeSelector"[^>]*role="group"[^>]*aria-label="Color theme"[^>]*>(.*?)</div>',
        doc,
        re.S,
    )
    assert selector_match is not None, f"Missing #themeSelector in {label}"
    selector_inner = selector_match.group(1)
    assert "onclick=" not in selector_inner

    buttons = re.findall(r"<button\b([^>]*)>(.*?)</button>", selector_inner, re.S)
    assert len(buttons) == 3, f"Expected 3 theme buttons in {label}"
    expected = [
        ("themeBtnLight", "light", "Light theme"),
        ("themeBtnDark", "dark", "Dark theme"),
        ("themeBtnSystem", "system", "System theme"),
    ]
    for (attrs, body), (btn_id, mode, aria_lbl) in zip(buttons, expected):
      assert f'id="{btn_id}"' in attrs, f"Missing {btn_id} in {label}"
      assert f'data-theme="{mode}"' in attrs
      assert f'aria-label="{aria_lbl}"' in attrs
      assert f'title="{aria_lbl}"' in attrs
      assert 'aria-pressed="false"' in attrs
      assert "<svg " in body and "</svg>" in body
      # Zero visible text inside button
      visible_text = re.sub(r"<[^>]+>", "", body).strip()
      assert visible_text == "", f"Unexpected text {visible_text!r} in {btn_id} ({label})"

    # Zero visible text directly inside #themeSelector outside buttons
    non_button_text = re.sub(r"<button\b.*?</button>", "", selector_inner, flags=re.S)
    non_button_text = re.sub(r"<[^>]+>", "", non_button_text).strip()
    assert non_button_text == "", f"Unexpected label text in #themeSelector ({label})"

    # Live OS preference listener & visual refresh hooks
    assert "addEventListener('change', handleSystemChange)" in doc
    assert "window.updateMapTheme(isDark)" in doc
    assert "window.redrawTimeline()" in doc
    assert "window.redrawEmbedding()" in doc


def test_stone_lighting_negated_shadow_and_modal_a11y():
  html_out = build_html({
      "attribution": {
          "input_text": "primurudem basilia donat in templum martis",
          "locations": [{"location_id": 53, "location_name": "Roma", "score": 0.8}],
          "top_year": 225,
      },
      "restoration": [{
          "input_text": "primurudem basilia donat in ??????????rtis",
          "top_prediction": "primurudem basilia donat in templum martis",
          "missing": [28],
          "predictions": [
              {"text": "primurudem basilia donat in templum martis", "restored": [28], "score": 0.9}
          ],
      }],
      "num_windows": 1,
  })
  # Must negate numerically (-x / 2) rather than string-prefixing '-' (which yields '--2px')
  assert "(-x / 2) + 'px ' + (-y / 2)" in html_out
  assert "'-' + (x/2)" not in html_out
  # Modal ARIA & Escape keyboard handling
  assert 'role="dialog" aria-modal="true" aria-labelledby="exportModalTitle"' in html_out
  assert 'aria-label="Close export dialog"' in html_out
  assert 'role="tablist"' in html_out
  assert 'role="tab"' in html_out
  assert "ev.key === 'Escape'" in html_out
  assert 'aria-pressed="true"' in html_out


def test_null_and_non_finite_json_inputs_render_without_crash():
  assert bce_ce(float("inf")) == ""
  assert bce_ce(float("nan")) == ""
  assert project_embedding_2d([float("nan"), float("inf")]) == (0.0, 0.0)
  px, py = project_embedding_2d([float("nan"), float("inf"), 1.0])
  assert -90.0 <= px <= 90.0 and -90.0 <= py <= 90.0

  malformed = {
      "attribution": {
          "input_text": None,
          "locations": None,
          "date_saliency": None,
          "location_saliency": [0.5],
          "year_distribution": {"bad": 0.5, "225": None, "235": 0.5},
          "top_year": None,
          "weighted_average_year": None,
      },
      "restoration": [{
          "input_text": None,
          "top_prediction": None,
          "missing": None,
          "predictions": None,
          "prediction_saliency": None,
      }],
      "contextualize": [{
          "ids": ["HD1"],
          "text": [None],
          "location_names": None,
          "location_ids": None,
          "date_min": None,
          "date_max": None,
          "score": [None],
          "partner_link": None,
          "ids_alt": None,
      }],
      "embedding": [float("nan"), float("inf")],
      "num_windows": None,
  }
  latex = generate_latex_apparatus(malformed)
  assert "Undated" in latex
  html_out = build_html(malformed)
  assert "<!DOCTYPE html>" in html_out
  assert "var projX = 0.0;" in html_out
  assert "var projX = nan;" not in html_out


def test_visualize_cli_fail_closed_bom_and_windows_stdio(tmp_path, project_root):
  script = os.path.join(project_root, "scripts", "visualize_results.py")
  clean_env = {
      k: v for k, v in os.environ.items() if k.upper() != "GOOGLE_MAPS_API_KEY"
  }

  # Empty --input and --output fail closed
  res_in = subprocess.run(
      [sys.executable, script, "--input="],
      capture_output=True,
      text=True,
      encoding="utf-8",
      env=clean_env,
  )
  assert res_in.returncode == 1
  assert "ERROR:" in res_in.stderr

  valid_json = tmp_path / "valid.json"
  valid_json.write_text(json.dumps({"num_windows": 1}), encoding="utf-8")
  res_out = subprocess.run(
      [sys.executable, script, f"--input={valid_json}", "--output="],
      capture_output=True,
      text=True,
      encoding="utf-8",
      env=clean_env,
  )
  assert res_out.returncode == 1
  assert "ERROR:" in res_out.stderr

  # Invalid JSON fails closed cleanly
  bad_json = tmp_path / "bad.json"
  bad_json.write_text("{not valid json", encoding="utf-8")
  res_bad = subprocess.run(
      [sys.executable, script, f"--input={bad_json}"],
      capture_output=True,
      text=True,
      encoding="utf-8",
      env=clean_env,
  )
  assert res_bad.returncode == 1
  assert "ERROR:" in res_bad.stderr

  # Non-object JSON fails closed
  list_json = tmp_path / "list.json"
  list_json.write_text("[1, 2, 3]", encoding="utf-8")
  res_list = subprocess.run(
      [sys.executable, script, f"--input={list_json}"],
      capture_output=True,
      text=True,
      encoding="utf-8",
      env=clean_env,
  )
  assert res_list.returncode == 1
  assert "Expected JSON object" in res_list.stderr

  # Non-existent parent directory for --output is created atomically
  nested_html = tmp_path / "nested" / "dashboard.html"
  res_nested = subprocess.run(
      [sys.executable, script, f"--input={valid_json}", f"--output={nested_html}"],
      capture_output=True,
      text=True,
      encoding="utf-8",
      env=clean_env,
  )
  assert res_nested.returncode == 0
  assert "<!DOCTYPE html>" in nested_html.read_text(encoding="utf-8")

  # BOM-prefixed JSON file parses cleanly
  bom_json = tmp_path / "bom.json"
  bom_json.write_bytes(b"\xef\xbb\xbf" + json.dumps({"num_windows": 1}).encode("utf-8"))
  res_bom = subprocess.run(
      [sys.executable, script, f"--input={bom_json}"],
      capture_output=True,
      env=clean_env,
  )
  assert res_bom.returncode == 0
  assert "<!DOCTYPE html>" in res_bom.stdout.decode("utf-8")

  # Windows cp1252 / cp437 stdio with Greek, em-dash, and space restoration (⎵)
  greek_payload = json.dumps(
      {
          "attribution": {
              "input_text": "ετους σ μηνος πανημου αγαθηι τυχηι",
              "locations": [{"location_id": 9, "location_name": "Attica", "score": 0.9}],
              "top_year": -330,
          },
          "restoration": [
              {
                  "input_text": "ετους?μηνος",
                  "top_prediction": "ετους μηνος",
                  "missing": [5],
                  "predictions": [
                      {"text": "ετους μηνος", "restored": [5], "score": 0.95}
                  ],
                  "prediction_saliency": [
                      {"text": "ετους μηνος", "restored_idx": 5, "saliency": [0.1] * 11}
                  ],
              }
          ],
          "num_windows": 1,
      },
      ensure_ascii=False,
  ).encode("utf-8")

  for encoding_name in ("cp1252", "cp437"):
    env = clean_env.copy()
    env["PYTHONIOENCODING"] = encoding_name
    res_win = subprocess.run(
        [sys.executable, script],
        input=greek_payload,
        capture_output=True,
        env=env,
    )
    assert res_win.returncode == 0, res_win.stderr.decode("utf-8", errors="replace")
    decoded = res_win.stdout.decode("utf-8")
    assert "Predicting The Past — Epigraphic Intelligence Dashboard" in decoded
    assert "ετους" in decoded
    assert "⎵" in decoded
