# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Organism enumeration for AlphaGenome DNA models."""

import enum

from alphagenome.protos.v1 import dna_model_pb2


class Organism(enum.Enum):
  """Enumeration of all the available organisms.

  Attributes:
    HOMO_SAPIENS: Human reference genome (GRCh38 / hg38).
    MUS_MUSCULUS: Mouse reference genome (GRCm38 / mm10).
  """

  HOMO_SAPIENS = dna_model_pb2.ORGANISM_HOMO_SAPIENS
  MUS_MUSCULUS = dna_model_pb2.ORGANISM_MUS_MUSCULUS

  def to_proto(self) -> dna_model_pb2.Organism:
    return self.value

  def __lt__(self, other: 'Organism') -> bool:
    if not isinstance(other, Organism):
      return NotImplemented
    return self.value < other.value
