import unittest

import pandas as pd

from battery_split import split_batteries


def make_df(battery_ids):
    return pd.DataFrame({"battery_id": battery_ids})


class TestSplitBatteries(unittest.TestCase):
    def test_moins_de_neuf_batteries_leve_une_erreur(self):
        df = make_df([f"B{i:04d}" for i in range(8)])
        with self.assertRaises(ValueError):
            split_batteries(df)

    def test_partition_sans_fuite_de_donnees(self):
        batteries = [f"B{i:04d}" for i in range(24)]
        df = make_df(batteries)

        train, val, test = split_batteries(df)

        self.assertEqual(len(test), 4)
        self.assertEqual(len(val), 4)
        self.assertEqual(len(train), len(batteries) - 8)

        train_set, val_set, test_set = set(train), set(val), set(test)
        self.assertEqual(train_set & val_set, set())
        self.assertEqual(train_set & test_set, set())
        self.assertEqual(val_set & test_set, set())
        self.assertEqual(train_set | val_set | test_set, set(batteries))


if __name__ == "__main__":
    unittest.main()
