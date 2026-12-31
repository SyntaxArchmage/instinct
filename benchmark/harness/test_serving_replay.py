import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serving_benchmark
import serving_fast
import serving_matrix
import serving_pressure
import serving_replay as serving


def preview(entry, *args):
    output = io.StringIO()
    with patch.object(sys, 'argv', ['test', '--example-csv', *args]), contextlib.redirect_stdout(output), \
            patch.object(serving, 'snapshot', side_effect=AssertionError('Unexpected GPU query')):
        entry.main()
    return list(csv.DictReader(io.StringIO(output.getvalue())))


class ServingReplayTest(unittest.TestCase):
    def test_fast_duration_and_concurrency(self):
        for entry in (serving_matrix, serving_benchmark):
            rows = preview(entry, '--fast', '300', '--concurrency', '2', '--engines', 'sglang', 'vllm')
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual((row['duration_s'], row['wall_s'], row['lanes'], row['server_cap']),
                                 ('300', '300', '2', '2'))
        for value in ('0', '-1', '1.5'):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                preview(serving_matrix, '--fast', value)

    def test_pressure_is_separate(self):
        pairs = preview(serving_pressure)
        self.assertEqual(len(pairs), 20)
        self.assertEqual(len({row['job'] for row in pairs}), 20)
        for enabled, disabled in zip(pairs[::2], pairs[1::2]):
            self.assertEqual((enabled['host_cache'], disabled['host_cache']), ('on', 'off'))
            for field in ('tier', 'lanes', 'sessions', 'scale', 'expected_shape', 'working_set_tokens'):
                self.assertEqual(enabled[field], disabled[field])
        self.assertEqual(len(preview(serving_pressure, '--profile', 'sized')), 8)

    def test_fast_keeps_full_workload(self):
        full = preview(serving_matrix)
        fast = preview(serving_matrix, '--fast')
        self.assertEqual([row['job'] for row in fast], [row['job'] for row in full])
        for row in fast:
            self.assertEqual((row['mode'], row['duration_s'], row['turns']), ('fast', '60', '30'))
            if row['status'] == 'complete':
                self.assertEqual(row['wall_s'], '60')
                self.assertEqual(int(row['requests_started']), int(row['requests']) + int(row['requests_censored']))

    def test_window_denominator_includes_unfinished_tail(self):
        class Protocol:
            SLOS = {'1s/50ms': (1, 0.05)}

            @staticmethod
            def pct(values, quantile):
                return values[0]

        raw = dict(observation=dict(start=100, end=160),
                   summary=dict(prompt_tokens=600, output_tokens=120, computed_share=0.5),
                   records=[dict(start=100, latency=4, ttft=0.5, tpot=0.02, max_gap=0.05)],
                   samples=[dict(t=90, power_w=500), dict(t=150, power_w=200)])
        result = serving_fast.window_metrics(raw, Protocol)
        self.assertEqual(result['goodput_1s/50ms_req_s'], 1 / 60)
        self.assertEqual(result['output_tok_per_s'], 2)
        self.assertEqual(result['energy_j_per_output_tok'], 100)
        raw.update(records=[], summary=dict(prompt_tokens=0, output_tokens=0, computed_share=None))
        empty = serving_fast.window_metrics(raw, Protocol)
        self.assertEqual(empty['requests_per_s'], 0)
        self.assertNotIn('ttft_p50_s', empty)
        self.assertNotIn('energy_j_per_output_tok', empty)

    def test_window_skips_probe_and_cuts_stream(self):
        window = serving_fast.Window(60)
        with patch('urllib.request.urlopen', return_value='probe'):
            self.assertEqual(window.open('health', 10), 'probe')
        self.assertIsNone(window.start)
        window.start = 100
        with patch.object(serving_fast.time, 'perf_counter', side_effect=[159, 160]):
            lines = window.lines([b'first', b'too late'])
            self.assertEqual(next(lines), b'first')
            with self.assertRaises(serving_fast.WindowClosed):
                next(lines)

    def test_matrix_partitions(self):
        full = preview(serving_matrix, '--tiers', '24', '32', '40', '48', '64', '80')
        default = preview(serving_matrix)
        extension = preview(serving_matrix, '--tiers', '32', '40', '64')
        self.assertEqual(default, preview(serving_matrix, '--tiers', '24', '48', '80'))
        self.assertEqual((len(full), len(default), len(extension)), (360, 180, 180))
        self.assertEqual(len({row['job'] for row in full}), 360)
        self.assertEqual({row['engine'] for row in default}, {'instinct', 'sglang', 'vllm', 'llama'})
        self.assertTrue(all(not row['profile'] for row in default))
        self.assertCountEqual(full, default + extension)
        self.assertEqual({row['model'] for row in full}, {'Qwen3.8-27B'})
        self.assertEqual({int(row['limit_mib']) for row in full}, {24564, 32607, 40960, 49140, 65536, 80000})

    def test_single_point_and_csv(self):
        rows = preview(serving_benchmark)
        self.assertEqual(len(rows), 15)
        self.assertEqual(rows, preview(serving_matrix, '--tiers', '24', '--workloads', 'owner',
                                       '--engines', 'instinct', 'sglang', 'vllm'))
        self.assertEqual(len(serving.FIELDS), len(set(serving.FIELDS)))
        self.assertEqual({int(row['lanes']) for row in rows}, {1, 2, 4, 8, 16})
        for row in rows:
            self.assertEqual(row['data_kind'], 'synthetic')
            self.assertEqual(row['server_cap'], row['lanes'])
            self.assertNotIn(None, row)
            self.assertNotIn(None, row.values())
        failed = [row for row in rows if row['status'] == 'failed']
        self.assertEqual({row['error'] for row in failed}, {'OOM, simulated', 'Timeout, simulated'})
        self.assertTrue(all(row['wall_s'] == row['peak_gpu_mib'] == '' for row in failed))

    def test_failed_cells_survive_resume(self):
        args = serving.parser('test').parse_args(['--lanes', '16', '--engines', 'instinct'])
        jobs = serving.cells(args, 'owner', 24)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            with patch.object(serving, 'RESULTS', root), \
                    patch.object(serving, 'snapshot', return_value={'0': dict(pids=[], util=0)}) as devices, \
                    patch.object(serving, 'gpu_query', side_effect=RuntimeError('simulated, failure')):
                for attempt in range(2):
                    self.assertEqual(serving.dispatch(root, jobs, ['0']), 1)
                devices.assert_called_once()
            with (root / 'summary.csv').open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row['status'], 'failed')
            self.assertIn('simulated, failure', row['error'])
            self.assertEqual(row['wall_s'], '')
            self.assertFalse((root / 'best-wall.csv').exists())

    def test_peaks_use_simultaneous_samples(self):
        samples = [dict(gpu_mib=22, host_pss_mib=20, host_rss_mib=24),
                   dict(gpu_mib=18, host_pss_mib=32, host_rss_mib=39)]
        result = serving.peaks(samples, '')
        self.assertEqual(result['peak_combined_mib'], 50)
        self.assertEqual(result['peak_gpu_mib'], 22)
        self.assertEqual(result['peak_host_pss_mib'], 32)
        with self.assertRaises(ValueError):
            serving.peaks([], '')

    def test_framework_limits(self):
        for tier, (limit, reserve, entries) in serving.TIERS.items():
            command = serving.framework_command(['--max-num-seqs', '2', '--gpu-memory-utilization', '0.285'],
                                                'vllm', 16, limit, 81559)
            self.assertEqual(command[1], '16')
            self.assertAlmostEqual(float(command[3]) * 81559 / limit, 0.285 * 81559 / 24564, places=6)
            self.assertIn('--enforce-eager', command)
        command = serving.framework_command(['--max-running-requests', '2', '--cuda-graph-max-bs-decode', '2',
                                             '--hicache-size', '32', '--mamba-full-memory-ratio', '0.35'],
                                            'sglang', 16, 24564, 81559)
        self.assertEqual(command[1::2], ['16', '16', '34', '0.65', 'disabled'])


if __name__ == '__main__':
    unittest.main()
