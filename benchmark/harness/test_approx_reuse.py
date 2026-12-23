import unittest
from unittest import mock

import approx_reuse as probe


def sample(task="code", length=128, expected=(7,)):
    target = [1] * length
    donor = target.copy()
    if task != "control":
        donor[0] = 2
    return task, "example", target, donor, [3] * probe.TAIL, expected


class ApproxReuseTest(unittest.TestCase):
    def test_position_matched_single_edit(self):
        valid = [sample("control"), sample()]
        self.assertEqual(len(probe.probe_input(valid).splitlines()), 2)
        for replacement in ([1] * 128, [2] * 128, [2] * 127):
            invalid = sample()
            invalid[3][:] = replacement
            with self.assertRaises(ValueError):
                probe.probe_input([invalid])

    @mock.patch.object(probe, "FILES", 1)
    def test_pilot_and_holdout(self):
        paths = ["docs/design/test.md", "inference/src/loader/file.cpp",
                 "inference/src/kernel/cpu/ops.cpp"] + ["other"] * 200
        def encode(text):
            return [int.from_bytes(text[pos:pos + 2].encode(), "big")
                    for pos in range(0, len(text), 2)]

        with mock.patch.object(probe, "source", side_effect=[
                "\n".join(paths), "a" * 1600, "b" * 1600]):
            pilot = list(probe.cases(encode))
        self.assertEqual({row[1] for row in pilot}, set(paths[:2]))
        self.assertEqual({row[0] for row in pilot}, {
            "control", "prose", "code", "tool_session", "tool_limit"})
        self.assertEqual(len(probe.probe_input(pilot).splitlines()), 12)
        with mock.patch.object(probe, "source", return_value="holdout"):
            rows = list(probe.holdout_cases(lambda text: list(range(400000)), paths, [4], [5]))
        controls = [row for row in rows if row[0] == "control"]
        self.assertEqual([len(row[2]) for row in controls], [128, 512, 128, 512])
        self.assertEqual(len(rows) - len(controls), 1024)
        self.assertEqual(rows[1][2][1], probe.PILOT_SPAN)
        self.assertEqual(rows[3][2][1], rows[1][-1][-1] + 1)

    def test_token_weighting_and_buckets(self):
        samples = [sample(), sample(expected=(7, 8, 9)), sample("prose", 512)]
        report = probe.summarize(samples, "2 3 7 8\n5 3 1 1 8 8 9 9\n3 3 2 2\n")
        self.assertEqual(report["code/128"]["delta_nll_per_token"], -0.25)
        self.assertEqual(report["code/128"]["top1_agreement"], 0.75)
        self.assertEqual(report["prose/512"]["top1_agreement"], 1.0)

    def test_reject_partial_nonfinite_or_divergent_control(self):
        for output in ("", "1 1 7", "1 1 7 7\n1 1 7 7", "1 nan 7 7", "1 2 7 7", "1 1 7 8"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                probe.summarize([sample("control")], output)


if __name__ == "__main__":
    unittest.main()
