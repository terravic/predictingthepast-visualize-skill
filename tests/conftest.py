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

"""Shared pytest fixtures for predictingthepast-visualize testing."""

import os
import sys
import pytest

# Ensure scripts directory is in sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS_DIR = os.path.join(_PROJECT_ROOT, 'scripts')
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)


@pytest.fixture
def synthetic_latin_text() -> str:
  """Returns a 100% synthetic Latin inscription sample."""
  return "primurudem basilia donat in ??????????rtis votum solvit libens merito"


@pytest.fixture
def synthetic_greek_text() -> str:
  """Returns a 100% synthetic Ancient Greek inscription sample."""
  return "ετους σ μηνος πανημου ??????????? αγαθηι τυχηι εδοξεν τηι βουληι"


@pytest.fixture
def synthetic_long_latin_text() -> str:
  """Returns a 100% synthetic overlength Latin inscription (>750 chars)."""
  unit = "imperator caesar marcus aurelius antoninus augustus pontifex maximus tribunicia potestate consul basilicam martis restituit . "
  return unit * 8  # ~1000 characters


@pytest.fixture
def project_root() -> str:
  """Returns the root directory of the skill."""
  return _PROJECT_ROOT
