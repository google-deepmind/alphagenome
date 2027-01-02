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
from alphagenome.data import junction_data
import numpy as np
import pandas as pd


class JunctionDataTest(parameterized.TestCase):

  def _assert_junction_data_equal(
      self,
      actual: junction_data.JunctionData,
      expected: junction_data.JunctionData,
      msg,
  ) -> None:
    pd.testing.assert_frame_equal(actual.metadata, expected.metadata)
    np.testing.assert_array_equal(actual.junctions, expected.junctions)
    np.testing.assert_array_equal(actual.values, expected.values)
    self.assertEqual(actual.interval, expected.interval, msg)
    self.assertEqual(actual.uns, expected.uns, msg)

  def setUp(self):
    super().setUp()
    self.addTypeEqualityFunc(
        junction_data.JunctionData, self._assert_junction_data_equal
    )

  def test_invalid_metadata_raises(self):
    metadata = pd.DataFrame({'name': ['foo', 'bar', 'baz']})
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.zeros((4, 2), dtype=np.float32)

    with self.assertRaisesRegex(
        ValueError, 'Number of tracks .* do not match.'
    ):
      junction_data.JunctionData(junctions, values, metadata)

  def test_invalid_junctions_raises(self):
    metadata = pd.DataFrame({'name': ['foo', 'bar', 'baz']})
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.zeros((4, 3), dtype=np.float32)

    with self.assertRaises(TypeError):
      junction_data.JunctionData(junctions, values, metadata)

  def test_duplicate_name_raises(self):
    metadata = pd.DataFrame({'name': ['foo', 'foo']})
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
    ])
    values = np.zeros((2, 2), dtype=np.float32)

    with self.assertRaisesRegex(
        ValueError, 'Metadata contain duplicated names'
    ):
      junction_data.JunctionData(junctions, values, metadata)

  def test_filter_by_ontology(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'ontology_curie': ['UBERON:0000005', 'UBERON:0000006'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.arange(4).reshape((2, 2)).astype(np.float32)
    filtered = junction_data.JunctionData(
        junctions, values, metadata
    ).filter_by_ontology('UBERON:0000005')

    expected = junction_data.JunctionData(
        junctions=np.array([
            genome.Interval('chr1', 10, 11, '+'),
            genome.Interval('chr1', 10, 11, '-'),
        ]),
        metadata=pd.DataFrame(
            {'name': ['foo'], 'ontology_curie': ['UBERON:0000005']}
        ),
        values=np.array([[0], [2]], dtype=np.float32),
    )
    self.assertEqual(filtered, expected)

  def test_filter_tracks_series_and_non_boolean_raises(self):
    metadata = pd.DataFrame(
        {'name': ['foo', 'bar'], 'data_source': ['encode', 'gtex']},
        index=[10, 20],
    )
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.arange(4, dtype=np.float32).reshape((2, 2))
    jdata = junction_data.JunctionData(junctions, values, metadata)

    filtered = jdata.filter_tracks(jdata.metadata['data_source'] == 'gtex')
    expected = junction_data.JunctionData(
        junctions=junctions,
        values=np.array([[1], [3]], dtype=np.float32),
        metadata=pd.DataFrame(
            {'name': ['bar'], 'data_source': ['gtex']}, index=[20]
        ),
    )
    self.assertEqual(filtered, expected)

    with self.assertRaisesRegex(ValueError, 'Boolean mask Series expected'):
      jdata.filter_tracks(pd.Series([0, 1]))

  def test_filter_to_strand(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr2', 10, 11, '-'),
        genome.Interval('chr2', 1, 2, '+'),
    ])
    values = np.arange(8).reshape((4, 2)).astype(np.float32)

    with self.subTest('positive_strand'):
      filtered = junction_data.JunctionData(
          junctions, values, metadata
      ).filter_to_positive_strand()

      expected = junction_data.JunctionData(
          junctions=np.array([
              genome.Interval('chr1', 10, 11, '+'),
              genome.Interval('chr2', 1, 2, '+'),
          ]),
          metadata=pd.DataFrame({'name': ['foo', 'bar']}),
          values=np.array([[0, 1], [6, 7]], dtype=np.float32),
      )
      self.assertEqual(filtered, expected)

    with self.subTest('negative_strand'):
      filtered = junction_data.JunctionData(
          junctions, values, metadata
      ).filter_to_negative_strand()
      expected = junction_data.JunctionData(
          junctions=np.array([
              genome.Interval('chr1', 10, 11, '-'),
              genome.Interval('chr2', 10, 11, '-'),
          ]),
          metadata=pd.DataFrame({'name': ['foo', 'bar']}),
          values=np.array([[2, 3], [4, 5]], dtype=np.float32),
      )
      self.assertEqual(filtered, expected)

  def test_filter_by_tissue(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'gtex_tissue': ['Brain_Cerebellum', 'Adipose_Subcutaneous'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.arange(4).reshape((2, 2)).astype(np.float32)
    filtered = junction_data.JunctionData(
        junctions, values, metadata
    ).filter_by_tissue('Brain_Cerebellum')

    expected = junction_data.JunctionData(
        junctions=np.array([
            genome.Interval('chr1', 10, 11, '+'),
            genome.Interval('chr1', 10, 11, '-'),
        ]),
        metadata=pd.DataFrame(
            {'name': ['foo'], 'gtex_tissue': ['Brain_Cerebellum']}
        ),
        values=np.array([[0], [2]], dtype=np.float32),
    )

    self.assertEqual(filtered, expected)

  def test_intersect_with_interval(self):
    metadata = pd.DataFrame({'name': ['foo', 'bar']})
    junctions = np.array([
        genome.Interval('chr1', 18, 20, '+'),
        genome.Interval('chr1', 15, 18, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr1', 1, 2, '+'),
    ])
    values = np.arange(8).reshape((4, 2)).astype(np.float32)
    interval = genome.Interval('chr1', 8, 17)
    junctions = junction_data.JunctionData(junctions, values, metadata)
    filtered = junctions.intersect_with_interval(interval)
    expected = junction_data.JunctionData(
        junctions=np.array([
            genome.Interval('chr1', 15, 18, '+'),
            genome.Interval('chr1', 10, 11, '-'),
        ]),
        metadata=pd.DataFrame({'name': ['foo', 'bar']}),
        values=np.array([[2, 3], [4, 5]], dtype=np.float32),
    )
    self.assertEqual(filtered, expected)

  def test_intersect_with_interval_empty(self):
    original = junction_data.JunctionData(
        junctions=np.array([], dtype=object),
        values=np.empty((0, 2), dtype=np.float32),
        metadata=pd.DataFrame({'name': ['foo', 'bar']}, index=[10, 20]),
        interval=genome.Interval('chr1', 0, 100),
        uns={'source': 'test'},
    )
    filtered = original.intersect_with_interval(genome.Interval('chr1', 8, 17))
    self.assertEqual(filtered, original)
    self.assertEqual(filtered.junctions.shape, (0,))
    self.assertEqual(filtered.values.shape, (0, 2))
    self.assertEqual(filtered.values.dtype, np.float32)

  def test_intersect_with_interval_after_disjoint_intersection(self):
    original = junction_data.JunctionData(
        junctions=np.array([genome.Interval('chr1', 10, 20, '+')]),
        values=np.array([[1, 2]], dtype=np.float32),
        metadata=pd.DataFrame({'name': ['foo', 'bar']}),
        interval=genome.Interval('chr1', 0, 100),
        uns={'source': 'test'},
    )
    empty = original.intersect_with_interval(genome.Interval('chr1', 30, 40))
    self.assertEmpty(empty.junctions)
    self.assertEqual(empty.values.shape, (0, 2))
    self.assertEqual(
        empty.intersect_with_interval(genome.Interval('chr1', 0, 100)), empty
    )

  @parameterized.parameters([
      dict(
          name='foo',
          k_threshold=0.0,
          strand='+',
          expected=[
              genome.Junction('chr1', 10, 11, '+', k=0),
              genome.Junction('chr2', 10, 11, '+', k=4),
          ],
      ),
      dict(
          name='foo',
          k_threshold=0.0,
          strand='-',
          expected=[
              genome.Junction('chr1', 10, 11, '-', k=2),
              genome.Junction('chr2', 10, 11, '-', k=6),
          ],
      ),
      dict(
          name='bar',
          k_threshold=4,
          strand='+',
          expected=[
              genome.Junction('chr2', 10, 11, '+', k=5),
          ],
      ),
      dict(
          name='unknown_track_name',
          k_threshold=None,
          strand='+',
          expected=[],
      ),
  ])
  def test_get_junctions_to_plot(self, name, k_threshold, strand, expected):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'ontology_curie': ['UBERON:0000005', 'UBERON:0000006'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr2', 10, 11, '+'),
        genome.Interval('chr2', 10, 11, '-'),
    ])
    values = np.arange(8).reshape((4, 2)).astype(np.float32)
    predictions = junction_data.JunctionData(junctions, values, metadata)

    with self.subTest('test_junctions'):
      actual = junction_data.get_junctions_to_plot(
          predictions=predictions,
          name=name,
          strand=strand,
          k_threshold=k_threshold,
      )
      self.assertEqual(actual, expected)
    with self.subTest('test_normalize_values'):
      self.assertEqual(
          predictions.normalize_values(total_k=10.0).values.sum(), 10.0
      )

  def test_with_name_suffix(self):
    metadata = pd.DataFrame({
        'name': ['track_1', 'track_2'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
    ])
    values = np.array([[1.0, 2.0]], dtype=np.float32)
    jdata = junction_data.JunctionData(junctions, values, metadata)
    suffixed = jdata.with_name_suffix('_suff')
    self.assertListEqual(list(suffixed.names), ['track_1_suff', 'track_2_suff'])
    self.assertListEqual(list(jdata.names), ['track_1', 'track_2'])

  def test_with_metadata_column(self):
    metadata = pd.DataFrame({
        'name': ['track_1', 'track_2'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
    ])
    values = np.array([[1.0, 2.0]], dtype=np.float32)
    jdata = junction_data.JunctionData(junctions, values, metadata)
    updated = jdata.with_metadata_column('biosample_name', 'cell_0')
    self.assertIn('biosample_name', updated.metadata.columns)
    self.assertListEqual(
        list(updated.metadata['biosample_name']), ['cell_0', 'cell_0']
    )
    self.assertNotIn('biosample_name', jdata.metadata.columns)

  def test_with_metadata_column_series(self):
    metadata = pd.DataFrame({
        'name': ['track_1', 'track_2'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
    ])
    values = np.array([[1.0, 2.0]], dtype=np.float32)
    jdata = junction_data.JunctionData(junctions, values, metadata)
    series_value = pd.Series(['a', 'b'])
    updated = jdata.with_metadata_column('new_col', series_value)
    self.assertIn('new_col', updated.metadata.columns)
    self.assertListEqual(list(updated.metadata['new_col']), ['a', 'b'])
    self.assertNotIn('new_col', jdata.metadata.columns)

  def test_filter_to_observed(self):
    metadata = pd.DataFrame({
        'name': ['track_0', 'track_1', 'track_2'],
        'imputation_mode': ['observed', 'imputed_supported', 'observed'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 20, '+'),
        genome.Interval('chr1', 15, 25, '-'),
    ])
    values = np.arange(6, dtype=np.float32).reshape((2, 3))
    jdata = junction_data.JunctionData(
        junctions=junctions,
        values=values,
        metadata=metadata,
        interval=genome.Interval('chr1', 0, 100),
    )

    filtered = jdata.filter_to_observed()

    expected = junction_data.JunctionData(
        junctions=junctions,
        values=np.array([[0, 2], [3, 5]], dtype=np.float32),
        metadata=pd.DataFrame(
            {
                'name': ['track_0', 'track_2'],
                'imputation_mode': ['observed', 'observed'],
            },
            index=[0, 2],
        ),
        interval=genome.Interval('chr1', 0, 100),
    )
    self.assertEqual(filtered, expected)

  def test_filter_to_observed_missing_column_raises(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'gtex_tissue': ['Liver', 'Lung'],
    })
    junctions = np.array([genome.Interval('chr1', 10, 20, '+')])
    values = np.array([[1.0, 2.0]], dtype=np.float32)
    jdata = junction_data.JunctionData(junctions, values, metadata)

    with self.assertRaisesRegex(
        ValueError,
        r"Column 'imputation_mode' not found in metadata\. Available columns:",
    ):
      jdata.filter_to_observed()

  def test_sub_and_add_matching_and_union_junctions(self):
    metadata = pd.DataFrame({'name': ['t0', 't1']})
    iv = genome.Interval('chr1', 0, 100)
    j1 = genome.Junction('chr1', 30, 50, '+')
    j2 = genome.Junction('chr1', 10, 20, '+')
    j3 = genome.Junction('chr1', 15, 35, '-')

    # Fast path: matching junctions preserve exact row order and Junction type.
    j_arr = np.array([j1, j2, j3], dtype=object)
    ref_same = junction_data.JunctionData(
        j_arr,
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
        metadata,
        iv,
    )
    alt_same = junction_data.JunctionData(
        j_arr,
        np.array([[2.5, 0.5], [1.0, 4.0], [8.0, 2.0]], dtype=np.float32),
        metadata,
        iv,
    )
    diff_same = alt_same - ref_same
    np.testing.assert_array_equal(diff_same.junctions, j_arr)
    np.testing.assert_allclose(
        diff_same.values,
        np.array([[1.5, -1.5], [-2.0, 0.0], [3.0, -4.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        (alt_same + ref_same).values,
        np.array([[3.5, 2.5], [4.0, 8.0], [13.0, 8.0]], dtype=np.float32),
    )

    # Union path: aligns differing junction sets, zero-fills absent entries.
    ref = junction_data.JunctionData(
        np.array([j2, j1], dtype=object),
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        metadata,
        iv,
    )
    alt = junction_data.JunctionData(
        np.array([j3, j2], dtype=object),
        np.array([[5.0, 1.0], [2.5, 0.5]], dtype=np.float32),
        metadata,
        iv,
    )
    expected_j = np.array([j2, j1, j3], dtype=object)
    diff_union = alt - ref
    self.assertEqual(
        diff_union,
        junction_data.JunctionData(
            expected_j,
            np.array([[1.5, -1.5], [-3.0, -4.0], [5.0, 1.0]], dtype=np.float32),
            metadata,
            iv,
        ),
    )
    self.assertIsInstance(diff_union.junctions[0], genome.Junction)
    self.assertEqual(
        alt + ref,
        junction_data.JunctionData(
            expected_j,
            np.array([[3.5, 2.5], [3.0, 4.0], [5.0, 1.0]], dtype=np.float32),
            metadata,
            iv,
        ),
    )

    # Non-None single-allele k is cleared on both fast and union paths.
    jk_a = genome.Junction('chr1', 10, 20, '+', k=5)
    jk_b = genome.Junction('chr1', 10, 20, '+', k=12)
    jd_a = junction_data.JunctionData(
        np.array([jk_a], dtype=object),
        np.array([[5.0, 1.0]], dtype=np.float32),
        metadata,
        iv,
    )
    jd_b = junction_data.JunctionData(
        np.array([jk_b], dtype=object),
        np.array([[12.0, 4.0]], dtype=np.float32),
        metadata,
        iv,
    )
    fast_diff = jd_a - jd_a
    union_diff = jd_b - jd_a
    self.assertIsNone(fast_diff.junctions[0].k)
    self.assertIsNone(union_diff.junctions[0].k)
    self.assertEqual(jk_a.k, 5)
    self.assertEqual(jk_b.k, 12)

  def test_sub_and_add_validation_and_normalize_negative(self):
    meta_a = pd.DataFrame({'name': ['t0']})
    meta_b = pd.DataFrame({'name': ['t1']})
    iv = genome.Interval('chr1', 0, 100)
    j = genome.Interval('chr1', 10, 20, '+')
    empty = junction_data.JunctionData(
        np.array([], dtype=object), np.empty((0, 1), dtype=np.float32), meta_a
    )
    self.assertEmpty((empty - empty).junctions)

    with self.assertRaisesRegex(TypeError, 'Must be a JunctionData object'):
      _ = empty - 1.0  # pyrefly: ignore[unsupported-operation]
    with self.assertRaisesRegex(ValueError, 'must have matching tracks'):
      _ = empty - junction_data.JunctionData(
          np.array([], dtype=object), np.empty((0, 1), dtype=np.float32), meta_b
      )

    one = junction_data.JunctionData(
        np.array([j]), np.array([[1.0]], dtype=np.float32), meta_a, iv
    )
    with self.assertRaisesRegex(ValueError, 'must have matching intervals'):
      _ = one - junction_data.JunctionData(
          np.array([j]), np.array([[1.0]], dtype=np.float32), meta_a, None
      )

    dup = junction_data.JunctionData(
        np.array([j, j]), np.array([[1.0], [2.0]], dtype=np.float32), meta_a, iv
    )
    with self.assertRaisesRegex(ValueError, 'Duplicate junction .* in left'):
      _ = dup - one
    with self.assertRaisesRegex(ValueError, 'Duplicate junction .* in right'):
      _ = one - dup

    signed = junction_data.JunctionData(
        np.array([j]), np.array([[-1.0]], dtype=np.float32), meta_a, iv
    )
    with self.assertRaisesRegex(ValueError, 'negative values'):
      signed.normalize_values()
    zeros = junction_data.JunctionData(
        np.array([j]), np.zeros((1, 1), dtype=np.float32), meta_a, iv
    )
    self.assertEqual(zeros.normalize_values().values.shape, (1, 1))


if __name__ == '__main__':
  absltest.main()
