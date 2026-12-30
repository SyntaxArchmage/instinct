import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cache_retention as probe
import cache_retention_gpu as gpu_probe


class CacheRetentionTest(unittest.TestCase):
    def test_ancestor_closure_and_capacity(self):
        tree = probe.Tree()
        paths = [tree.path(blocks) for blocks in ([1, 2, 3], [1, 4, 5],
                                                [1, 2, 6], [7, 8, 9])]
        for policy in probe.POLICIES:
            cache = probe.Cache(tree, 4, policy, free_blocks=1)
            for session, path in enumerate(paths * 3):
                cache.access(path, session % 2)
                self.assertLessEqual(len(cache.resident), 4)
                self.assertTrue(set(path).issubset(cache.resident))
                for node in cache.resident:
                    self.assertTrue(tree.parent[node] == 0 or tree.parent[node] in cache.resident)
                    children = sum(tree.parent[child] == node for child in cache.resident)
                    self.assertEqual(cache.live_children[node], children)

    def test_future_topology_does_not_affect_eviction(self):
        past = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        for policy in probe.POLICIES:
            results = []
            for future in ([], [[1, 10], [1, 2, 11]]):
                tree = probe.Tree()
                paths = [tree.path(blocks) for blocks in past + future]
                cache = probe.Cache(tree, 6, policy, free_blocks=1)
                results.append([cache.access(path, session) for session, path in enumerate(paths[:3])])
                results.append(sorted(cache.resident))
            self.assertEqual(results[:2], results[2:])

    def test_compulsory_restore_and_hit_accounting(self):
        records = [(0, [1, 2]), (1, [3, 4]), (0, [1, 2]), (0, [1, 2, 5])]
        result = probe.replay(records, 3 * 64, 64, "lru", 0)
        self.assertEqual(result["compulsory_tokens"], 5 * 64)
        self.assertEqual(result["unlimited_host_restore_tokens"], 64)
        self.assertEqual(result["no_host_recompute_tokens"], 6 * 64)
        self.assertEqual(result["hit_tokens"], 3 * 64)

    def test_free_tail_redistributes_eviction(self):
        records = [(0, [1, 2, 3, 4]), (1, [5, 6, 7, 8]),
                   (2, [9, 10]), (0, [1, 2, 3, 4])]
        lru = probe.replay(records, 8 * 64, 64, "lru", 0)
        free = probe.replay(records, 8 * 64, 64, "free-tail", 64)
        self.assertEqual(lru["request_metrics"][3]["hit_blocks"], 2)
        self.assertEqual(free["request_metrics"][3]["hit_blocks"], 3)
        self.assertGreater(free["free_evictions"], 0)

    def test_belady_relaxation_matches_exhaustive_independent_cache(self):
        accesses = [1, 2, 3, 1, 2, 4, 1, 2]
        states = {frozenset(): 0}
        capacity = 2
        for node in accesses:
            following = {}
            for resident, cost in states.items():
                if node in resident:
                    options = [(resident, cost)]
                else:
                    available = resident | {node}
                    options = [(frozenset(choice), cost + 1)
                               for choice in itertools.combinations(available, min(capacity, len(available)))
                               if node in choice]
                for choice, cost in options:
                    following[choice] = min(following.get(choice, cost), cost)
            states = following
        self.assertEqual(probe.belady_relaxation([accesses], capacity), min(states.values()))

    def test_reject_oversized_request(self):
        with self.assertRaises(ValueError):
            probe.replay([(0, [1, 2])], 64, 64, "lru", 0)

    def test_pipeline_prediction_is_explicit_cost_model(self):
        records = [(0, [1, 2]), (1, [3, 4]), (0, [1, 2, 5])]
        result = probe.replay(records, 192, 64, "lru", 0,
                              curve=[(192, 3.0)], transfer_us=1000)
        self.assertAlmostEqual(result["predicted_serial_host_prefill_s"], 5.064)
        self.assertAlmostEqual(result["predicted_ideal_pipeline_prefill_s"], 5.0)
        predictions = probe.calibrated_predictions(result, [(192, 3.0)], 1000)
        for key, value in predictions.items():
            self.assertAlmostEqual(value, result[key])

    def test_reject_invalid_calibration(self):
        for curve, transfer in (([(64, 1), (128, 0.5)], 1), ([(64, 1)], -1),
                                ([(64, float("nan"))], 1)):
            with self.assertRaises(ValueError):
                probe.replay([(0, [1])], 64, 64, "lru", 0, curve, transfer)

    def test_gpu_preflight_filters_compute_processes_by_uuid(self):
        responses = ["0, GPU-a, 100, 1024, H800\n1, GPU-b, 0, 14, H800\n",
                     "GPU-a, 42\n"]
        with mock.patch.object(gpu_probe.subprocess, "check_output", side_effect=responses):
            devices = gpu_probe.snapshot()
        self.assertEqual(devices["0"]["pids"], [42])
        self.assertEqual(devices["1"]["pids"], [])

    def test_gpu_launch_uses_monitored_uuid(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(gpu_probe, "snapshot", return_value={
                    "1": {"uuid": "GPU-b", "pids": []}}), \
                    mock.patch.object(gpu_probe.subprocess, "Popen") as launch, \
                    mock.patch.object(gpu_probe.threading, "Thread"):
                guard = gpu_probe.Guard(["server"], "1", Path(directory) / "server.log")
                self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-b")
                self.assertEqual(launch.call_args.kwargs["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
                guard.finish(stop=True)


if __name__ == "__main__":
    unittest.main()
