import unittest

import numpy as np
import pandas as pd

from env import TradingEnv
from evaluation import build_test_window, metrics, run


class EvaluationTests(unittest.TestCase):
    def make_data(self, size):
        index = pd.date_range(
            "2024-01-02 09:30",
            periods=size,
            freq="15min",
            tz="America/New_York",
        )
        prices = np.arange(100.0, 100.0 + size)
        df = pd.DataFrame(
            {"open": prices, "close": prices, "high": prices, "low": prices},
            index=index,
        )
        feats = pd.DataFrame({"feature": np.arange(size, dtype=float)}, index=index)
        return df, feats

    def test_agent_state_uses_current_close_not_next_open(self):
        df, feats = self.make_data(8)
        df.loc[df.index[1], "open"] = 101.0
        df.loc[df.index[1], "close"] = 102.0
        df.loc[df.index[2], "open"] = 120.0

        env = TradingEnv(df, feats, window=1, allow_short=False, flatten_eod=False)
        self.assertTrue(callable(env.close))
        env.reset()
        obs, _, _, _, _ = env.step(1)

        self.assertAlmostEqual(obs[-4], (102.0 / 101.0 - 1.0) * 50.0)

    def test_test_window_evaluates_every_test_decision(self):
        df, feats = self.make_data(12)
        test_mask = np.zeros(len(df), dtype=bool)
        test_mask[4:8] = True
        df_test, feats_test, start, end = build_test_window(df, feats, test_mask, window=3)

        env = TradingEnv(
            df_test,
            feats_test,
            window=3,
            allow_short=False,
            flatten_eod=False,
            eval_start=start,
            eval_end=end,
        )
        rets, _, _ = run(env, lambda _: 1)

        self.assertEqual(len(rets), 4)
        self.assertEqual(start, 2)
        self.assertEqual(end, 6)

    def test_drawdown_includes_initial_capital(self):
        result = metrics(np.array([-0.1, 0.0]), bars_per_year=1)

        self.assertAlmostEqual(result["ret_%"], -10.0)
        self.assertAlmostEqual(result["maxDD_%"], -10.0)


if __name__ == "__main__":
    unittest.main()
