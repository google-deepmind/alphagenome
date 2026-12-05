# Copyright 2024 Google LLC.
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

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import genome
from alphagenome.data import track_data
import jaxtyping
import numpy as np
import pandas as pd


class TrackDataInitTest(parameterized.TestCase):

  @parameterized.product(copy=[True, False], include_ontologies=[True, False])
  def test_valid_init_properties(self, copy: bool, include_ontologies: bool):
    values = np.arange(15).reshape((5, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    if include_ontologies:
      metadata['ontology_curie'] = [
          'UBERON:0000005',
          'UBERON:0000007',
          None,
      ]
    tdata = track_data.TrackData(values, metadata)
    if copy:
      tdata = tdata.copy()
    self.assertListEqual(tdata.positional_axes, [0])
    self.assertEqual(tdata.num_tracks, 3)
    self.assertEqual(tdata.width, 5)
    self.assertEqual(tdata.resolution, 1)
    self.assertListEqual(list(tdata.names), ['first', 'first', 'second'])
    self.assertListEqual(list(tdata.strands), ['+', '-', '.'])
    if include_ontologies:
      self.assertIsNotNone(tdata.ontology_terms)
      self.assertEqual(
          pd.Series([
              o.ontology_curie if o is not None else None
              for o in tdata.ontology_terms
          ]).tolist(),
          metadata['ontology_curie'].tolist(),
      )
    else:
      self.assertIsNone(tdata.ontology_terms)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_valid_positional_axis(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata)
    self.assertLen(tdata.positional_axes, num_positional)

  def test_invalid_init(self):
    values = np.arange(12).reshape((2, 2, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    with self.assertRaises(ValueError):
      # Missing strand
      track_data.TrackData(values, metadata[['name', 'other']])
    with self.assertRaises(ValueError):
      # Missing name
      track_data.TrackData(values, metadata[['strand', 'other']])
    with self.assertRaises(ValueError):
      # Not matching number of tracks
      track_data.TrackData(values[:, :, :2], metadata)
    with self.assertRaises(ValueError):
      # Not matching positional axis
      track_data.TrackData(values[:1], metadata)
    with self.assertRaises(ValueError):
      # Not matching interval width
      track_data.TrackData(
          values, metadata, interval=genome.Interval('chr1', 0, 3)
      )

  def test_invalid_value_types_raises(self):
    values = np.array(['foo', 'bar', 'baz'], dtype=str)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    with self.assertRaises(jaxtyping.TypeCheckError):
      track_data.TrackData(values, metadata)


class TrackDataSlicingTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_slice_by_positions(self, num_positional: int):
    # Values are [0,1,2] if num_positional=0, [[0,1,2],[3,4,5]] if
    # num_positional=1, etc.
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    interval = genome.Interval('chr1', 0, 4)
    tdata = track_data.TrackData(
        values, metadata, resolution=2, interval=interval
    )
    assert tdata.interval is not None
    self.assertIsNotNone(tdata.interval)
    self.assertEqual(tdata.interval.start, 0)
    self.assertEqual(tdata.interval.end, 4)
    # Note that track data with no positional axes has a width of 0 and so
    # cannot be sliced in this way.
    if num_positional:
      # Slicing to the full width (no-op).
      tdata2 = tdata.slice_by_positions(0, 4)
      assert tdata2.interval is not None
      self.assertEqual(tdata2.width, tdata.width)
      # Slicing to half the width.
      tdata2 = tdata.slice_by_positions(0, 2)
      self.assertEqual(tdata2.values.shape, tuple([1] * num_positional + [3]))
      self.assertIsNotNone(tdata2.interval)
      self.assertEqual(tdata2.interval.start, 0)
      self.assertEqual(tdata2.interval.end, 2)
      self.assertEqual(tdata2.width, tdata2.interval.width)
      self.assertEqual(tdata2.width, 2)
      # Fails because (end - start) is not evenly divisible by resolution.
      with self.assertRaises(ValueError):
        tdata.slice_by_positions(0, 3)
      with self.assertRaises(ValueError):
        tdata.slice_by_positions(0, 1)
    # Fails because there are no positional axes to slice into.
    else:
      self.assertEqual(tdata.width, 0)
      with self.assertRaises(ValueError):
        tdata.slice_by_positions(0, 4)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_slice_by_interval(self, num_positional: int):
    # Values are [0,1,2] if num_positional=0, [[0,1,2],[3,4,5]] if
    # num_positional=1, etc.
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    interval = genome.Interval('chr1', 1, 5)
    tdata = track_data.TrackData(
        values, metadata, resolution=2, interval=interval
    )
    assert tdata.interval is not None

    if num_positional:
      # Slicing to the full width (no-op).
      tdata2 = tdata.slice_by_interval(interval)
      assert tdata2.interval is not None
      self.assertEqual(tdata2.width, tdata.width)
      # Slicing to half the width.
      tdata2 = tdata.slice_by_interval(genome.Interval('chr1', 1, 3))
      self.assertEqual(tdata2.values.shape, tuple([1] * num_positional + [3]))
      self.assertIsNotNone(tdata2.interval)
      self.assertEqual(tdata2.interval.start, 1)
      self.assertEqual(tdata2.interval.end, 3)
      self.assertEqual(tdata2.width, tdata2.interval.width)
      self.assertEqual(tdata2.width, 2)
      # Fails because (end - start) is not evenly divisible by resolution.
      with self.assertRaisesRegex(ValueError, r'match_resolution=True'):
        tdata.slice_by_interval(genome.Interval('chr1', 1, 4))
      with self.assertRaisesRegex(ValueError, r'match_resolution=True'):
        tdata.slice_by_interval(genome.Interval('chr1', 1, 2))

      # Same would work if we set match_resolution=True.
      tdata2 = tdata.slice_by_interval(
          genome.Interval('chr1', 1, 4), match_resolution=True
      )
      self.assertIsNotNone(tdata2.interval)
      self.assertEqual(tdata2.interval.start, 1)
      self.assertEqual(tdata2.interval.end, 5)
      tdata2 = tdata.slice_by_interval(
          genome.Interval('chr1', 2, 5), match_resolution=True
      )
      self.assertIsNotNone(tdata2.interval)
      self.assertEqual(tdata2.interval.start, 1)
      self.assertEqual(tdata2.interval.end, 5)
      tdata2 = tdata.slice_by_interval(
          genome.Interval('chr1', 3, 5), match_resolution=True
      )
      self.assertIsNotNone(tdata2.interval)
      self.assertEqual(tdata2.interval.start, 3)
      self.assertEqual(tdata2.interval.end, 5)
    else:
      # Fails because there are no positional axes to slice into.
      self.assertEqual(tdata.width, 0)
      with self.assertRaises(ValueError):
        tdata.slice_by_interval(interval)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_pad(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    if num_positional:
      self.assertEqual(tdata.width, 4)
    tdata2 = tdata.pad(0, 0)
    self.assertEqual(tdata2.width, tdata.width)
    tdata2 = tdata.pad(2, 0)
    self.assertEqual(tdata2.values.shape, tuple([3] * num_positional + [3]))
    if num_positional:
      self.assertEqual(tdata2.width, 6)
    with self.assertRaises(ValueError):
      tdata.pad(1, 1)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_resize(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(
        values,
        metadata,
        resolution=2,
        interval=(genome.Interval('chr1', 0, 4) if num_positional else None),
    )
    if num_positional:
      self.assertEqual(tdata.width, 4)
    tdata2 = tdata.resize(4)
    self.assertEqual(tdata2.width, tdata.width)
    tdata2 = tdata.resize(6)
    self.assertEqual(tdata2.values.shape, tuple([3] * num_positional + [3]))
    if num_positional:
      self.assertEqual(tdata2.width, 6)
    tdata2 = tdata.resize(2)
    self.assertEqual(tdata2.values.shape, tuple([1] * num_positional + [3]))
    if num_positional:
      self.assertEqual(tdata2.width, 2)
    # Pad and crop to reach the same original array.
    tdata2 = tdata.resize(6).resize(4)
    if num_positional:
      self.assertEqual(tdata2.width, 4)
    self.assertTrue(np.all(tdata2.values == tdata.values))
    if num_positional:
      with self.assertRaises(ValueError):
        tdata.resize(5)


class TrackDataUpDownSampleTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0, aggregation_type=track_data.AggregationType.SUM),
      dict(num_positional=1, aggregation_type=track_data.AggregationType.SUM),
      dict(num_positional=2, aggregation_type=track_data.AggregationType.SUM),
      dict(num_positional=0, aggregation_type=track_data.AggregationType.MAX),
      dict(num_positional=1, aggregation_type=track_data.AggregationType.MAX),
      dict(num_positional=2, aggregation_type=track_data.AggregationType.MAX),
  ])
  def test_upsample(
      self, num_positional: int, aggregation_type: track_data.AggregationType
  ):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.float32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.upsample(resolution=1, aggregation_type=aggregation_type)
    self.assertEqual(tdata2.width, tdata.width)
    self.assertEqual(tdata2.values.shape, tuple([4] * num_positional + [3]))
    if aggregation_type == track_data.AggregationType.SUM:
      self.assertEqual(tdata2.values.sum(), tdata.values.sum())
    elif aggregation_type == track_data.AggregationType.MAX:
      self.assertEqual(tdata2.values.max(), tdata.values.max())
    with self.assertRaises(ValueError):
      tdata.upsample(resolution=4)

  @parameterized.parameters([
      dict(
          num_positional=0,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=2,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=0,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=2,
          aggregation_type=track_data.AggregationType.MAX,
      ),
  ])
  def test_downsample(
      self, num_positional: int, aggregation_type: track_data.AggregationType
  ):
    values = (
        np.arange(4**num_positional * 3)
        .reshape([4] * num_positional + [3])
        .astype(np.float32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=1)
    tdata2 = tdata.downsample(resolution=2, aggregation_type=aggregation_type)
    self.assertEqual(tdata2.width, tdata.width)
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [3]))
    if aggregation_type == track_data.AggregationType.SUM:
      self.assertEqual(tdata2.values.sum(), tdata.values.sum())
    elif aggregation_type == track_data.AggregationType.MAX:
      self.assertEqual(tdata2.values.max(), tdata.values.max())
    tdata = track_data.TrackData(values, metadata, resolution=2)
    with self.assertRaises(ValueError):
      tdata.downsample(resolution=1)

  @parameterized.parameters([
      dict(
          num_positional=0,
          resolution=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=1,
          resolution=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=2,
          resolution=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=0,
          resolution=4,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=1,
          resolution=4,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=2,
          resolution=4,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=0,
          resolution=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=1,
          resolution=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=2,
          resolution=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=0,
          resolution=4,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=1,
          resolution=4,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=2,
          resolution=4,
          aggregation_type=track_data.AggregationType.MAX,
      ),
  ])
  def test_change_resolution(
      self,
      num_positional: int,
      resolution: int,
      aggregation_type: track_data.AggregationType,
  ):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.float32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.change_resolution(
        resolution=resolution, aggregation_type=aggregation_type
    )
    self.assertEqual(tdata2.width, tdata.width)
    self.assertEqual(
        tdata2.values.shape,
        tuple([tdata2.width // resolution] * num_positional + [3]),
    )
    if aggregation_type == track_data.AggregationType.SUM:
      self.assertEqual(tdata2.values.sum(), tdata.values.sum())
    elif aggregation_type == track_data.AggregationType.MAX:
      self.assertEqual(tdata2.values.max(), tdata.values.max())


class TrackDataTrackSubsetTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_tracks(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_tracks([False, True, False])
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), ['first'])
    self.assertListEqual(list(tdata2.strands), ['-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

    tdata_series = tdata.filter_tracks(tdata.metadata['strand'] == '-')
    np.testing.assert_array_equal(tdata_series.values, tdata2.values)
    pd.testing.assert_frame_equal(tdata_series.metadata, tdata2.metadata)

  def test_filter_tracks_non_boolean_series_raises(self):
    values = np.arange(6, dtype=np.float32).reshape((2, 3))
    metadata = pd.DataFrame(
        {'name': ['a', 'b', 'c'], 'strand': ['+', '-', '.']}
    )
    tdata = track_data.TrackData(values, metadata, resolution=1)
    with self.assertRaisesRegex(ValueError, 'Boolean mask Series expected'):
      tdata.filter_tracks(pd.Series([0, 1, 2]))

  @parameterized.parameters([
      dict(num_positional=0, strand='+'),
      dict(num_positional=1, strand='+'),
      dict(num_positional=2, strand='+'),
      dict(num_positional=0, strand='-'),
      dict(num_positional=1, strand='-'),
      dict(num_positional=2, strand='-'),
      dict(num_positional=0, strand='.'),
      dict(num_positional=1, strand='.'),
      dict(num_positional=2, strand='.'),
  ])
  def test_filter_to_strand(self, num_positional: int, strand: str):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    if strand == '+':
      tdata2 = tdata.filter_to_positive_strand()
      name = 'first'
      other = 'foo'
    elif strand == '-':
      tdata2 = tdata.filter_to_negative_strand()
      name = 'first'
      other = 'foo'
    elif strand == '.':
      tdata2 = tdata.filter_to_unstranded()
      name = 'second'
      other = 'bar'
    else:
      raise ValueError(f'Invalid strand: {strand}')
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), [name])
    self.assertListEqual(list(tdata2.strands), [strand])
    self.assertEqual(tdata2.metadata['other'].iloc[0], other)
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_nonpositive_nonnegative_strand(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_to_nonpositive_strand()
    self.assertListEqual(list(tdata2.strands), ['-', '.'])
    tdata2 = tdata.filter_to_nonnegative_strand()
    self.assertListEqual(list(tdata2.strands), ['+', '.'])

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_to_stranded(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_to_stranded()
    self.assertEqual(tdata2.num_tracks, 2)
    self.assertListEqual(list(tdata2.names), ['first', 'first'])
    self.assertListEqual(list(tdata2.strands), ['+', '-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [2]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_to_observed(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'imputation_mode': ['observed', 'imputed_supported', 'observed'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_to_observed()
    self.assertEqual(tdata2.num_tracks, 2)
    self.assertListEqual(list(tdata2.names), ['first', 'second'])
    self.assertListEqual(list(tdata2.strands), ['+', '.'])
    self.assertListEqual(
        list(tdata2.metadata['imputation_mode']), ['observed', 'observed']
    )
    np.testing.assert_array_equal(tdata2.values, values[..., [0, 2]])

  def test_filter_to_observed_missing_column(self):
    values = np.arange(6).reshape((2, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    with self.assertRaisesRegex(
        ValueError, "Column 'imputation_mode' not found in metadata"
    ):
      tdata.filter_to_observed()

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_select_tracks_by_index(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.select_tracks_by_index([1])
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), ['first'])
    self.assertListEqual(list(tdata2.strands), ['-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_select_tracks_by_name(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.select_tracks_by_name(['first'])
    self.assertEqual(tdata2.num_tracks, 2)
    self.assertListEqual(list(tdata2.names), ['first', 'first'])
    self.assertListEqual(list(tdata2.strands), ['+', '-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [2]))
    tdata2 = tdata.select_tracks_by_name(['second'])
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), ['second'])
    self.assertListEqual(list(tdata2.strands), ['.'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'bar')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_groupby(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2_dict = tdata.groupby('other')
    self.assertListEqual(list(tdata2_dict.keys()), ['foo', 'bar'])
    self.assertListEqual(list(tdata2_dict['foo'].names), ['first', 'first'])
    self.assertListEqual(list(tdata2_dict['bar'].names), ['second'])
    self.assertEqual(tdata2_dict['foo'].num_tracks, 2)
    self.assertEqual(tdata2_dict['bar'].num_tracks, 1)
    self.assertEqual(tdata2_dict['foo'].width, tdata.width)
    self.assertEqual(tdata2_dict['bar'].width, tdata.width)


class TrackDataGetItemTest(parameterized.TestCase):

  def _get_test_data(self, num_positional: int):
    shape = [4] * num_positional + [5] if num_positional > 0 else [5]
    values = np.arange(np.prod(shape)).reshape(shape).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['a', 'b', 'c', 'c', 'd'],
        'strand': ['.', '.', '-', '+', '.'],
    })
    interval = genome.Interval('chr1', 10, 14) if num_positional > 0 else None
    return track_data.TrackData(
        values, metadata, resolution=1, interval=interval
    )

  @parameterized.parameters([
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_positional_slice(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    sliced_tdata = tdata[1:3]
    self.assertEqual(sliced_tdata.width, 2)
    expected_shape = tuple([2] * num_positional + [5])
    assert sliced_tdata.interval is not None
    self.assertEqual(sliced_tdata.values.shape, expected_shape)
    self.assertEqual(sliced_tdata.interval.start, 11)
    self.assertEqual(sliced_tdata.interval.end, 13)

    with self.assertRaises(IndexError):
      _ = tdata[1:3:2]

  @parameterized.parameters([
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_positional_interval(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    sub_interval = genome.Interval('chr1', 11, 13)
    sliced_tdata = tdata[sub_interval]
    self.assertEqual(sliced_tdata.width, 2)
    expected_shape = tuple([2] * num_positional + [5])
    assert sliced_tdata.interval is not None
    self.assertEqual(sliced_tdata.values.shape, expected_shape)
    self.assertEqual(sliced_tdata.interval, sub_interval)

  @parameterized.parameters([
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_positional_int(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    sliced_tdata = tdata[1]
    self.assertEqual(sliced_tdata.width, 1)
    expected_shape = tuple([1] * num_positional + [5])
    assert sliced_tdata.interval is not None
    self.assertEqual(sliced_tdata.values.shape, expected_shape)
    self.assertEqual(sliced_tdata.interval.start, 11)
    self.assertEqual(sliced_tdata.interval.end, 12)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_track_slice(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    # Full slice
    sliced_tdata = tdata[:, :]
    self.assertEqual(sliced_tdata.num_tracks, 5)
    pd.testing.assert_frame_equal(sliced_tdata.metadata, tdata.metadata)
    np.testing.assert_array_equal(sliced_tdata.values, tdata.values)

    # Slice with stop
    sliced_tdata = tdata[:, :4]
    self.assertEqual(sliced_tdata.num_tracks, 4)
    self.assertListEqual(list(sliced_tdata.names), ['a', 'b', 'c', 'c'])

    # Slice with start
    sliced_tdata = tdata[:, 1:]
    self.assertEqual(sliced_tdata.num_tracks, 4)
    self.assertListEqual(list(sliced_tdata.names), ['b', 'c', 'c', 'd'])

    # Slice with start and stop
    sliced_tdata = tdata[:, 1:4]
    self.assertEqual(sliced_tdata.num_tracks, 3)
    self.assertListEqual(list(sliced_tdata.names), ['b', 'c', 'c'])
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = 3
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

  def test_getitem_track_slice_with_no_positional(self):
    tdata = self._get_test_data(0)
    sliced_tdata = tdata[1:4]
    self.assertEqual(sliced_tdata.num_tracks, 3)
    self.assertListEqual(list(sliced_tdata.names), ['b', 'c', 'c'])
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = 3
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_track_int(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    sliced_tdata = tdata[:, 1]
    self.assertEqual(sliced_tdata.num_tracks, 1)
    self.assertListEqual(list(sliced_tdata.names), ['b'])
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = 1
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_track_indices(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    # List of ints
    sliced_tdata = tdata[:, [0, 2, 4]]
    self.assertEqual(sliced_tdata.num_tracks, 3)
    self.assertListEqual(list(sliced_tdata.names), ['a', 'c', 'd'])
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = 3
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

    # Numpy array of ints
    sliced_tdata = tdata[:, np.array([0, 2, 4])]
    self.assertEqual(sliced_tdata.num_tracks, 3)
    self.assertListEqual(list(sliced_tdata.names), ['a', 'c', 'd'])
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

  @parameterized.product(
      [dict(num_positional=p) for p in [0, 1, 2]],
      [
          dict(
              track_names=['a', 'd'],
              expected_names=['a', 'd'],
              expected_num_tracks=2,
          ),
          dict(
              track_names=np.array(['a', 'd']),
              expected_names=['a', 'd'],
              expected_num_tracks=2,
          ),
          dict(
              track_names=['c'],
              expected_names=['c', 'c'],
              expected_num_tracks=2,
          ),
          dict(
              track_names=np.array(['c']),
              expected_names=['c', 'c'],
              expected_num_tracks=2,
          ),
      ],
  )
  def test_getitem_track_names(
      self,
      num_positional: int,
      track_names: list[str] | np.ndarray,
      expected_names: list[str],
      expected_num_tracks: int,
  ):
    tdata = self._get_test_data(num_positional)
    sliced_tdata = tdata[:, track_names]
    self.assertEqual(sliced_tdata.num_tracks, expected_num_tracks)
    self.assertListEqual(list(sliced_tdata.names), expected_names)
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = expected_num_tracks
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_track_name_str(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    # Single track
    sliced_tdata = tdata[:, 'a']
    self.assertEqual(sliced_tdata.num_tracks, 1)
    self.assertListEqual(list(sliced_tdata.names), ['a'])
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = 1
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

    # Duplicated track name
    sliced_tdata = tdata[:, 'c']
    self.assertEqual(sliced_tdata.num_tracks, 2)
    self.assertListEqual(list(sliced_tdata.names), ['c', 'c'])
    expected_shape = list(tdata.values.shape)
    expected_shape[-1] = 2
    self.assertEqual(sliced_tdata.values.shape, tuple(expected_shape))

  @parameterized.parameters([
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_getitem_combined(self, num_positional: int):
    tdata = self._get_test_data(num_positional)
    # Positional slice and track name list
    sliced_tdata = tdata[1:3, ['a', 'c']]
    self.assertEqual(sliced_tdata.width, 2)
    self.assertEqual(sliced_tdata.num_tracks, 3)  # 'c' is duplicated
    self.assertListEqual(list(sliced_tdata.names), ['a', 'c', 'c'])
    expected_shape = tuple([2] * num_positional + [3])
    self.assertEqual(sliced_tdata.values.shape, expected_shape)
    assert sliced_tdata.interval is not None
    self.assertEqual(sliced_tdata.interval.start, 11)
    self.assertEqual(sliced_tdata.interval.end, 13)

  def test_getitem_errors(self):
    tdata = self._get_test_data(1)
    with self.assertRaises(IndexError):
      _ = tdata[1.0]
    with self.assertRaises(IndexError):
      _ = tdata[:, 1.0]
    with self.assertRaises(IndexError):
      _ = tdata[1:4:2, :]
    with self.assertRaises(IndexError):
      _ = tdata['a']  # string is not supported for positional

    tdata = self._get_test_data(0)
    with self.assertRaises(IndexError):
      _ = tdata[genome.Interval('chr1', 10, 14)]


class TrackDataReverseComplementTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_reverse_complement(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.reverse_complement()
    if num_positional == 0:
      self.assertTrue(np.all(tdata2.values[[1, 0, 2]] == tdata.values))
    elif num_positional == 1:
      self.assertTrue(np.all(tdata2.values[::-1, [1, 0, 2]] == tdata.values))
    elif num_positional == 2:
      self.assertTrue(
          np.all(tdata2.values[::-1, ::-1, [1, 0, 2]] == tdata.values)
      )
    self.assertListEqual(list(tdata2.names), list(tdata.names))
    self.assertListEqual(list(tdata2.strands), ['-', '+', '.'])

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_reverse_complement_raises(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'third', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    with self.assertRaises(ValueError):
      # Not matching number of strands by name
      tdata.reverse_complement()

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_reverse_complement_raises_unmatched_name(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 4)
        .reshape([2] * num_positional + [4])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'third', 'fourth'],
        'strand': ['+', '-', '+', '-'],
        'other': ['foo', 'foo', 'bar', 'baz'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    with self.assertRaises(ValueError):
      # The strand counts are balanced overall (two + and two -), but only
      # "first" has both strands under the same name. "third" and "fourth"
      # each appear on a single strand, so they cannot be paired.
      tdata.reverse_complement()


class TrackDataConcatTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
      dict(num_positional=0, new_metadata_values=['tdata1', 'tdata2']),
      dict(num_positional=0, new_metadata_values=['tdata1', None]),
  ])
  def test_concat(
      self, num_positional: int, new_metadata_values: list[str] | None = None
  ):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata1 = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata1, resolution=2, uns={'a': 1})
    metadata2 = pd.DataFrame({
        'name': ['third', 'third', 'fourth'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata2 = track_data.TrackData(values, metadata2, resolution=2, uns={'a': 1})
    with self.assertRaises(ValueError):
      track_data.concat([tdata, tdata])
    tdata3 = track_data.concat(
        [tdata, tdata2],
        ('new_column', new_metadata_values) if new_metadata_values else None,
    )
    self.assertEqual(tdata3.num_tracks, 6)
    self.assertEqual(tdata3.width, tdata.width)
    self.assertIsNone(tdata3.uns)
    self.assertEqual(tdata3.values.shape, tuple([2] * num_positional + [6]))
    self.assertLen(tdata3.metadata, 6)
    if new_metadata_values:
      # Expect error if the column already exists.
      with self.assertRaises(ValueError):
        track_data.concat([tdata, tdata2], ('name', new_metadata_values))
      self.assertSequenceEqual(
          list(tdata3.metadata['new_column'].unique()),
          pd.Series(new_metadata_values).to_list(),
      )
    else:
      self.assertNotIn('new_column', tdata3.metadata.columns)


class TrackDataInterleaveTest(absltest.TestCase):

  def test_interleave(self):
    values_1 = np.array(
        [
            [0.0, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.3, 0.5, 0.6, 0.7],
            [0.2, 0.4, 0.7, 0.8, 0.9],
        ],
        dtype=np.float32,
    )
    metadata_1 = pd.DataFrame({
        'name': ['track_0', 'track_1', 'track_2', 'track_3', 'track_4'],
        'strand': '.',
        'gtex_tissue': ['BLADDER', 'LIVER', 'LIVER', 'STOMACH', 'STOMACH'],
        'padding': [False, False, False, False, True],
    })
    values_2 = -1 * values_1
    metadata_2 = metadata_1.copy()
    data_1 = track_data.TrackData(values=values_1, metadata=metadata_1)
    data_2 = track_data.TrackData(values=values_2, metadata=metadata_2)
    track_datas = [data_1, data_2]
    name_prefixes = ['REF_', 'ALT_']
    interleaved_track_data = track_data.interleave(track_datas, name_prefixes)
    expected_values = np.array(
        [
            [0.0, -0.0, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5],
            [0.1, -0.1, 0.3, -0.3, 0.5, -0.5, 0.6, -0.6, 0.7, -0.7],
            [0.2, -0.2, 0.4, -0.4, 0.7, -0.7, 0.8, -0.8, 0.9, -0.9],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(
        interleaved_track_data.values, expected_values
    )
    expected_metadata = pd.DataFrame({
        'name': [
            'REF_track_0',
            'ALT_track_0',
            'REF_track_1',
            'ALT_track_1',
            'REF_track_2',
            'ALT_track_2',
            'REF_track_3',
            'ALT_track_3',
            'REF_track_4',
            'ALT_track_4',
        ],
        'strand': ['.', '.', '.', '.', '.', '.', '.', '.', '.', '.'],
        'gtex_tissue': [
            'BLADDER',
            'BLADDER',
            'LIVER',
            'LIVER',
            'LIVER',
            'LIVER',
            'STOMACH',
            'STOMACH',
            'STOMACH',
            'STOMACH',
        ],
        'padding': [
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
            True,
        ],
    })
    pd.testing.assert_frame_equal(
        interleaved_track_data.metadata, expected_metadata
    )


class TrackDataHelperMethodsTest(parameterized.TestCase):

  def test_with_name_suffix(self):
    values = np.arange(15).reshape((5, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'second', 'third'],
        'strand': ['+', '-', '.'],
    })
    tdata = track_data.TrackData(values, metadata)
    suffixed = tdata.with_name_suffix('_suffix')
    self.assertListEqual(
        list(suffixed.names), ['first_suffix', 'second_suffix', 'third_suffix']
    )
    # Check that original is not modified
    self.assertListEqual(list(tdata.names), ['first', 'second', 'third'])

  def test_with_metadata_column(self):
    values = np.arange(15).reshape((5, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'second', 'third'],
        'strand': ['+', '-', '.'],
    })
    tdata = track_data.TrackData(values, metadata)
    updated = tdata.with_metadata_column('biosample_name', 'cell_0')
    self.assertIn('biosample_name', updated.metadata.columns)
    self.assertListEqual(
        list(updated.metadata['biosample_name']), ['cell_0', 'cell_0', 'cell_0']
    )
    self.assertNotIn('biosample_name', tdata.metadata.columns)

  def test_with_metadata_column_series(self):
    values = np.arange(15).reshape((5, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'second', 'third'],
        'strand': ['+', '-', '.'],
    })
    tdata = track_data.TrackData(values, metadata)
    series_value = pd.Series(['a', 'b', 'c'])
    updated = tdata.with_metadata_column('new_col', series_value)
    self.assertIn('new_col', updated.metadata.columns)
    self.assertListEqual(list(updated.metadata['new_col']), ['a', 'b', 'c'])
    self.assertNotIn('new_col', tdata.metadata.columns)


class AlignAlternateTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'snv',
          0,
          genome.Variant('chr1', 3, 'A', 'T'),
          [1, 2, 3, 4, 5, 6],
          [1, 2, 3, 4, 5, 6],
      ),
      (
          'mnv',
          0,
          genome.Variant('chr1', 2, 'ACG', 'TTT'),
          [1, 2, 3, 4, 5, 6],
          [1, 2, 3, 4, 5, 6],
      ),
      (
          'ins_1bp',
          0,
          genome.Variant('chr1', 3, 'A', 'AT'),
          [1, 2, 3, 9, 5, 6],
          [1, 2, 9, 5, 6, 0],
      ),
      (
          'ins_multi_anchor',
          0,
          genome.Variant('chr1', 2, 'AC', 'ACGTT'),
          [1, 2, 4, 9, 3, 8],
          [1, 2, 9, 0, 0, 0],
      ),
      (
          'ins_right_edge',
          0,
          genome.Variant('chr1', 5, 'A', 'ATTT'),
          [1, 2, 3, 4, 5, 9],
          [1, 2, 3, 4, 9, 0],
      ),
      (
          'del_2bp_nonzero_start',
          100,
          genome.Variant('chr1', 102, 'ACG', 'A'),
          [1, 2, 5, 6, 7, 8],
          [1, 2, 0, 0, 5, 6],
      ),
      (
          'del_multi_anchor',
          0,
          genome.Variant('chr1', 2, 'ACGT', 'AC'),
          [1, 2, 3, 6, 7, 8],
          [1, 2, 3, 0, 0, 6],
      ),
      (
          'del_right_edge',
          0,
          genome.Variant('chr1', 4, 'ACG', 'A'),
          [1, 2, 3, 4, 5, 6],
          [1, 2, 3, 4, 0, 0],
      ),
  )
  def test_align_alternate(self, interval_start, variant, values, expected):
    interval = genome.Interval(
        'chr1', interval_start, interval_start + len(values)
    )
    alt = track_data.TrackData(
        values=np.array(values, dtype=np.float32)[:, None],
        metadata=pd.DataFrame({'name': ['t0'], 'strand': ['+']}),
        resolution=1,
        interval=interval,
    )
    aligned = alt.align_alternate(variant)
    np.testing.assert_allclose(
        aligned.values, np.array(expected, dtype=np.float32)[:, None]
    )
    self.assertEqual(aligned.interval, interval)
    self.assertFalse(np.shares_memory(aligned.values, alt.values))

  def test_align_alternate_multiple_tracks(self):
    alt = track_data.TrackData(
        values=np.array(
            [[1, 10], [4, 20], [2, 90], [7, 30], [5, 50], [6, 60]],
            dtype=np.float32,
        ),
        metadata=pd.DataFrame({'name': ['t0', 't1'], 'strand': ['+', '-']}),
        resolution=1,
        interval=genome.Interval('chr1', 10, 16),
    )
    aligned = alt.align_alternate(genome.Variant('chr1', 12, 'G', 'GTT'))
    np.testing.assert_allclose(
        aligned.values,
        np.array(
            [[1, 10], [7, 90], [5, 50], [6, 60], [0, 0], [0, 0]],
            dtype=np.float32,
        ),
    )

  @parameterized.named_parameters(
      ('no_interval', (6, 1), 1, None, genome.Variant('chr1', 3, 'A', 'AT')),
      (
          'low_res',
          (4, 1),
          128,
          genome.Interval('chr1', 0, 512),
          genome.Variant('chr1', 3, 'A', 'AT'),
      ),
      (
          '2d_contact',
          (6, 6, 1),
          1,
          genome.Interval('chr1', 0, 6),
          genome.Variant('chr1', 3, 'A', 'AT'),
      ),
      (
          'out_of_range',
          (6, 1),
          1,
          genome.Interval('chr1', 10, 16),
          genome.Variant('chr1', 3, 'A', 'AT'),
      ),
      (
          'empty_ref',
          (6, 1),
          1,
          genome.Interval('chr1', 0, 6),
          genome.Variant('chr1', 1, '', 'A'),
      ),
      (
          'empty_alt',
          (6, 1),
          1,
          genome.Interval('chr1', 0, 6),
          genome.Variant('chr1', 1, 'A', ''),
      ),
  )
  def test_align_alternate_validation_errors(
      self, shape, resolution, interval, variant
  ):
    td = track_data.TrackData(
        values=np.ones(shape, dtype=np.float32),
        metadata=pd.DataFrame({'name': ['t0'], 'strand': ['+']}),
        resolution=resolution,
        interval=interval,
    )
    with self.assertRaises(ValueError):
      td.align_alternate(variant)


if __name__ == '__main__':
  absltest.main()
