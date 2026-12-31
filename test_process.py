import unittest
from io import BytesIO

import openpyxl

from process import detect_header, load_data, sheet_names

def book(*sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for i, rows in enumerate(sheets):
        ws = wb.create_sheet(f"S{i}")
        for row in rows:
            ws.append(row)
    out = BytesIO()
    wb.save(out)
    return out

TABLE = [["Name", "Kind", "Size", "Price"], ["a", "x", 1, 2.5], ["b", "y", 2, 3.5]]

class HeaderTests(unittest.TestCase):
    def check(self, rows, expected):
        file = book(rows)
        self.assertEqual(detect_header(file, "a.xlsx"), expected)
        return load_data(file, "a.xlsx", 0, expected)

    def test_normal_tables_start_at_row_one(self):
        self.check(TABLE, 1)
        self.check([["Only"], [1], [2]], 1)
        self.check([["Country", 2020, 2021], ["x", 1, 2]], 1)
        self.check([["Name", "Kind", None, None, None, None], ["a", "x", 1, 2, 3, 4]], 1)
        self.check([["City", "State", "Sales"], ["USA"], ["a", "b", 1]], 1)

    def test_titles_and_blank_rows_are_skipped(self):
        for above in ([["Sales report"]], [["Sales report"], [], ["Made by me"], []], [[], []]):
            with self.subTest(above=above):
                df = self.check([*above, *TABLE], len(above) + 1)
                self.assertEqual(list(df), TABLE[0])
                self.assertEqual(df["Size"].tolist(), [1, 2])

    def test_wide_title_adds_no_columns(self):
        df = self.check([["Title"], [None] * 8 + ["note"], *TABLE], 3)
        self.assertEqual(list(df), TABLE[0])

    def test_any_sheet_can_be_read(self):
        file = book(TABLE, [["Title"], ["x", "y", "z"], [1, 2, 3]])
        self.assertEqual(sheet_names(file, "a.xlsx"), ["S0", "S1"])
        self.assertEqual(detect_header(file, "a.xlsx", "S1"), 2)
        self.assertEqual(list(load_data(file, "a.xlsx", "S1", 2)), ["x", "y", "z"])

    def test_csv(self):
        for text, row in [("a,b,c\n1,2,3\n", 1), ("Report\n\na;b;c\n1;2;3\n", 3),
                          ("Sales, 2024\na\tb\tc\n1\t2\t3\n", 2), ("\ufeffa,b\n1,2\n", 1)]:
            with self.subTest(text=text):
                file = BytesIO(text.encode("utf-8"))
                self.assertEqual(detect_header(file, "a.csv"), row)
                self.assertEqual(list(load_data(file, "a.csv", 0, row))[:2], ["a", "b"])
        latin = BytesIO("Città,b\nForlì,2\n".encode("latin-1"))
        self.assertEqual(list(load_data(latin, "a.csv", 0, detect_header(latin, "a.csv"))), ["Città", "b"])

    def test_empty_sheet(self):
        self.assertEqual(detect_header(book([]), "a.xlsx"), 1)

if __name__ == "__main__":
    unittest.main()
