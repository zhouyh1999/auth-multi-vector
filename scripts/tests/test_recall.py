import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recall import ground_truth, score_row, select_rows, settings_for


class RecallTest(unittest.TestCase):
    def test_each_cutoff_uses_both_prefixes_and_keeps_short_results(self):
        gold = {2: {1, 2}, 4: {1, 2, 3, 4}}
        row = dict(document_ids=[4, 1, 7], candidate_count=3)
        self.assertEqual(score_row(row, gold, 4, 12, 8), {2: 1, 4: 2})
        self.assertEqual(score_row(dict(document_ids=[], candidate_count=0), gold, 4, 12, 8), {2: 0, 4: 0})
        with self.assertRaisesRegex(ValueError, 'invalid GEM ranking'):
            score_row(dict(document_ids=[1, 1], candidate_count=2), gold, 4, 12, 8)

    def test_ms_gt_checks_encoder_order_even_when_original_ids_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'inputs').mkdir()
            rows = work / 'inputs/query-rows.json'
            rows.write_text('[[100,1,7],[207,0,11]]')
            cfg = dict(dataset='msmarco1024', queries=2, documents=4)
            path = work / 'gt.npz'
            np.savez(path, metadata=json.dumps(dict(cfg, k=2)), query_rows=[0, 1],
                     query_ids=[100, 207], encoder_rows=[1, 0], document_ids=[[2, 0], [3, 1]])
            self.assertEqual(ground_truth(path, 'msmarco1024', work, cfg, 2)[0].tolist(), [100, 207])
            rows.write_text('[[100,0,7],[207,1,11]]')
            with self.assertRaisesRegex(ValueError, 'encoder rows'):
                ground_truth(path, 'msmarco1024', work, cfg, 2)

    def test_query_selection_and_search_limits(self):
        args = argparse.Namespace(rows=None, prefix=None, all=False, sample=5, seed=42)
        selection, rows = select_rows(args, 100)
        self.assertEqual(selection, 'sample')
        self.assertEqual(rows, sorted(set(rows)))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows, select_rows(args, 100)[1])
        args.sample, args.prefix = None, 2
        self.assertEqual(select_rows(args, 100), ('prefix', [0, 1]))
        with self.assertRaisesRegex(ValueError, 'RERANK'):
            settings_for(100, [(4, 128, 256)])
        self.assertTrue(all(s['k'] <= s['rerank_k'] <= s['ef_search'] for s in settings_for(400, None)))


if __name__ == '__main__':
    unittest.main()
