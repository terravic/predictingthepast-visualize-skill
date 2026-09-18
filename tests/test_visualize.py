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
import pytest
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
  assert "themeToggle" in html_out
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
  assert "maps.googleapis.com/maps/api/js?key=AIzaMockKey123" in html_out
  assert "Google Maps API (GCP Project Authenticated)" in html_out
