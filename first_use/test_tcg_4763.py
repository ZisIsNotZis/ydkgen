"""Small constraint and independent checker tests; no inference or fixture weights."""
import unittest

from generate import Pool
from validate import issues


class Scheduling(unittest.TestCase):
    def test_shared_alias_cannot_consume_last_extra_seat_for_main(self):
        # Card 11 is the Extra print of 10 for this deliberately mixed synthetic group.
        db = {10: (2, 0, 1), 11: (2, 10, 0x41), 20: (3, 0, 1)}
        pool = Pool([0, 10, 11, 20], db, {10: 1, 20: 1}, 1, 1)
        self.assertEqual(list(pool.choices()), [(2, 10, 1), (3, 20, 0)])
        pool.take(20, 0)
        self.assertEqual(list(pool.choices()), [(2, 10, 1)])
        pool.take(10, 1)
        self.assertEqual(list(pool.choices()), [])
        with self.assertRaisesRegex(ValueError, 'no deck'):
            Pool([0, 10, 11, 20], db, {10: 1, 20: 0}, 1, 1)

    def test_alternate_printings_total_and_alias_ban(self):
        db = {i: (0, 2, 1) for i in range(100, 140)}
        db.update({200: (100, 3, 1), 201: (200, 2, 1)})
        main = list(range(100, 140))
        self.assertEqual(issues((main, [], [200, 201]), db, {}), set())
        self.assertEqual(issues((main, [], [200, 200, 201]), db, {}), {'alias-copy-limit', 'tcg-ban-limit'})
        self.assertEqual(issues((main, [], [200, 201]), db, {100: 2}), {'tcg-ban-limit'})


if __name__ == '__main__':
    unittest.main()
