import unittest
from datetime import datetime
from io import BytesIO
from unittest.mock import patch

import openpyxl
from openpyxl.comments import Comment
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

from export import design_warnings, export_excel, inspect_workbook, track_columns
from process import load_data
from transform import Step, apply_step

COLORS = ["FFFF0000", "FF00FF00", "FF0000FF", "FFFFFF00"]

def workbook(extra=None):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    for row in [["City", None, "Price", "Date"], ["Fes", None, "$1,200", datetime(2024, 1, 5)],
                ["Rabat", None, "$5", datetime(2024, 2, 1)], ["Fes", None, "$1,200", datetime(2024, 1, 5)],
                ["Agadir", None, "$90", datetime(2024, 3, 1)]]:
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(size=20, bold=True)
    for r, color in enumerate(COLORS, start=2):
        ws.cell(r, 1).fill = PatternFill("solid", fgColor=color)
        ws.row_dimensions[r].height = 10 + r
    ws["D2"].number_format = "dd/mm/yyyy"
    ws.column_dimensions["A"].width = 33
    ws.column_dimensions["C"].width = 44
    ws.freeze_panes = "A2"
    other = wb.create_sheet("Notes")
    other["A1"], other["A2"] = "keep me", "=1+1"
    other["A1"].font = Font(size=30)
    if extra:
        extra(wb, ws)
    out = BytesIO()
    wb.save(out)
    return out.getvalue()

def clean(data, *steps, sheet=0, header=1):
    original = df = load_data(BytesIO(data), "a.xlsx", sheet, header)
    for step in steps:
        df = apply_step(df, step)
    sources = track_columns({c: c for c in original.columns}, steps)
    warnings = design_warnings(inspect_workbook(data, sheet, header), original, df, sources)
    wb = openpyxl.load_workbook(BytesIO(export_excel(data, original, df, sources,
                                                      sheet, header)))
    return wb, wb.worksheets[sheet] if isinstance(sheet, int) else wb[sheet], warnings

DEDUPE = Step(op="drop_duplicates")

class ExportTests(unittest.TestCase):
    def test_rows_keep_their_design_after_delete_and_sort(self):
        _, ws, _ = clean(workbook(), DEDUPE, Step(op="sort", column="City", ascending=True))
        self.assertEqual([c.value for c in ws["A"]], ["City", "Agadir", "Fes", "Rabat"])
        self.assertEqual([ws.cell(r, 1).fill.fgColor.rgb for r in (2, 3, 4)],
                         [COLORS[3], COLORS[0], COLORS[1]])
        self.assertEqual([ws.row_dimensions[r].height for r in (2, 3, 4)], [15, 12, 13])
        self.assertEqual((ws["A1"].font.sz, ws.column_dimensions["A"].width), (20, 33))
        self.assertEqual(ws["D3"].number_format, "dd/mm/yyyy")
        self.assertEqual(ws.freeze_panes, "A2")

    def test_columns_keep_their_design_after_drop_rename_and_convert(self):
        _, ws, _ = clean(workbook(), Step(op="drop_columns", column="Unnamed: 1"),
                         Step(op="rename", column="Price", new_name="Cost"),
                         Step(op="convert_type", column="Cost", to="number"))
        self.assertEqual([c.value for c in ws[1]], ["City", "Cost", "Date"])
        self.assertEqual(ws["B2"].value, 1200)
        self.assertEqual((ws.column_dimensions["B"].width, ws["B1"].font.sz), (44, 20))

    def test_blank_header_stays_blank(self):
        _, ws, _ = clean(workbook(), DEDUPE)
        self.assertIsNone(ws["B1"].value)

    def test_new_columns_copy_the_design_before_them(self):
        _, ws, _ = clean(workbook(), Step(op="one_hot", column="City"))
        self.assertEqual(ws["D1"].value, "City_Agadir")
        self.assertEqual(ws["D1"].font.sz, 20)
        self.assertEqual((ws["D2"].value, ws["D2"].number_format), (0, "General"))

    def test_other_sheets_are_kept(self):
        wb, _, _ = clean(workbook(), DEDUPE)
        self.assertEqual(wb.sheetnames, ["Data", "Notes"])
        self.assertEqual((wb["Notes"]["A1"].font.sz, wb["Notes"]["A2"].value), (30, "=1+1"))

    def test_excel_table_is_resized(self):
        def add(wb, ws):
            ws["B1"] = "Area"
            table = Table(displayName="T", ref="A1:D5")
            table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
            ws.add_table(table)
        _, ws, warnings = clean(workbook(add), DEDUPE, Step(op="drop_columns", column="Area"),
                         Step(op="rename", column="City", new_name="Town"))
        self.assertEqual(warnings, [])
        table = ws.tables["T"]
        self.assertEqual((table.ref, table.autoFilter.ref if table.autoFilter else "A1:C4"),
                         ("A1:C4", "A1:C4"))
        self.assertEqual([c.name for c in table.tableColumns], ["Town", "Price", "Date"])
        self.assertEqual(table.tableStyleInfo.name, "TableStyleMedium9")

    def test_text_that_looks_like_a_formula_stays_text(self):
        def add(wb, ws):
            ws["A3"].value = "=danger"
            ws["A3"].data_type = "s"
        _, ws, _ = clean(workbook(add), DEDUPE)
        self.assertEqual((ws["A3"].value, ws["A3"].data_type), ("=danger", "s"))

    def test_plain_design_has_no_warning(self):
        self.assertEqual(clean(workbook(), DEDUPE)[2], [])

    def test_warns_about_what_is_lost(self):
        def add(wb, ws):
            ws["C5"] = "=1+2"
            ws["A2"].comment = Comment("hi", "me")
            ws.merge_cells("A3:B3")
            ws.conditional_formatting.add("C2:C5", CellIsRule(operator="lessThan", formula=["1"]))
            wb["Notes"]["B1"] = "=Data!A2"
        data = workbook(add)
        _, ws, warnings = clean(data, Step(op="drop_columns", column="Unnamed: 1"))
        text = " | ".join(warnings)
        for word in ("formulas in the cleaned", "other sheets", "merged", "colour rules", "comments"):
            self.assertIn(word, text)
        self.assertEqual(len(ws.merged_cells.ranges), 0)
        self.assertIsNone(ws["A2"].comment)
        # Nothing moves when only values change, so these survive
        _, ws, warnings = clean(data, Step(op="trim_text", column="City"))
        self.assertEqual(len(warnings), 1)
        self.assertEqual((len(ws.merged_cells.ranges), ws["A2"].comment.text), (1, "hi"))

    def test_filled_cells_use_the_format_of_nearby_values(self):
        def add(wb, ws):
            for r, (value, fmt) in enumerate([(10, "$0.00"), (None, "General"), (30, "0.0%"),
                                              (None, "General")], start=2):
                ws.cell(r, 3).value, ws.cell(r, 3).number_format = value, fmt
        _, ws, _ = clean(workbook(add), Step(op="fill_missing", column="Price", method="mean"))
        self.assertEqual([ws.cell(r, 3).number_format for r in range(2, 6)],
                         ["$0.00", "$0.00", "0.0%", "0.0%"])
        self.assertEqual(ws["C3"].value, 20)

    def test_filled_format_stays_within_its_section(self):
        wb = openpyxl.Workbook()
        ws = wb.active
        for row in [["Name", "Kind", "Size", "Sales"], ["USA"], ["a", "x", 1, 10], ["b", "x", 2, 20],
                    ["JAPAN"], ["c", "y", 3, None], ["d", "y", 4, None], ["e", "y", 5, 30]]:
            ws.append(row)
        ws["D3"].number_format = ws["D4"].number_format = "$0"
        ws["D8"].number_format = "¥0"
        out = BytesIO()
        wb.save(out)
        fill = Step(op="fill_missing", column="Sales", method="mean")
        for extra in ([], [Step(op="sort", column="Size", ascending=False)]):
            _, ws, _ = clean(out.getvalue(), fill, *extra)
            found = {ws.cell(r, 1).value: ws.cell(r, 4) for r in range(2, 9)}
            self.assertEqual([found[n].number_format for n in "cd"], ["¥0", "¥0"])
            self.assertEqual([found["c"].value, found["USA"].value], [20, None])

    def test_title_above_the_table_is_untouched(self):
        def add(wb, ws):
            ws = wb["Notes"]
            ws["A2"] = None
            ws["A1"].hyperlink = "https://example.com"
            ws.merge_cells("A1:E1")
            ws["E2"] = "far note"
            ws.row_dimensions[1].height = 50
            for r, row in enumerate([["ID", "Junk", "Town"], [1, None, "b"], [1, None, "b"],
                                     [2, None, "a"]], start=4):
                for c, value in enumerate(row, start=1):
                    ws.cell(r, c, value)
            ws["C7"].fill = PatternFill("solid", fgColor=COLORS[0])
            ws.row_dimensions[7].height = 40
            ws.add_table(Table(displayName="T", ref="A4:C7"))
        wb, ws, warnings = clean(workbook(add), DEDUPE, Step(op="drop_columns", column="Junk"),
                                 Step(op="sort", column="Town"), sheet="Notes", header=4)
        self.assertEqual([[c.value for c in row] for row in ws["A4:C7"]],
                         [["ID", "Town", None], [2, "a", None], [1, "b", None], [None] * 3])
        self.assertEqual((ws["A1"].value, ws["A1"].font.sz, ws["E2"].value), ("keep me", 30, "far note"))
        self.assertEqual([str(r) for r in ws.merged_cells.ranges], ["A1:E1"])
        self.assertEqual(ws["A1"].hyperlink.target, "https://example.com")
        self.assertEqual((ws["B5"].fill.fgColor.rgb, ws.row_dimensions[5].height,
                          ws.row_dimensions[1].height), (COLORS[0], 40, 50))
        self.assertEqual(ws.tables["T"].ref, "A4:B6")
        self.assertFalse(any("merged" in w or "tables" in w for w in warnings))
        self.assertEqual(wb["Data"]["A2"].value, "Fes")

    def test_calculated_columns_use_the_right_format(self):
        def add(wb, ws):
            for r in range(2, 6):
                ws.cell(r, 3).value, ws.cell(r, 3).number_format = r * 10, "$0.00" if r < 4 else "€0"
        def calc(column, formula):
            return Step(op="calculate", column=column, formula=formula)
        _, ws, _ = clean(workbook(add), calc("Double", "[Price] + [Price]"), calc("Ratio", "[Price] / [Double]"),
                         Step(op="rename", column="Double", new_name="Twice"), calc("Tax", "[Twice] * 0.2"),
                         Step(op="sort", column="Price", ascending=False))
        self.assertEqual([c.value for c in ws[1]][4:], ["Twice", "Ratio", "Tax"])
        for column, expected in ((5, ["€0", "€0", "$0.00", "$0.00"]), (6, ["General"] * 4),
                                 (7, ["€0", "€0", "$0.00", "$0.00"])):
            self.assertEqual([ws.cell(r, column).number_format for r in range(2, 6)], expected)
        self.assertEqual((ws["E2"].value, ws["E1"].font.sz), (100, 20))

    def test_falls_back_to_csv(self):
        self.assertIn("csv_only", inspect_workbook(b"not a workbook"))
        with patch("export.MAX_SHEET_BYTES", 10):
            design = inspect_workbook(workbook())
        self.assertIn("too large", design_warnings(design, None, None, None)[0])

    def test_all_rows_removed(self):
        _, ws, _ = clean(workbook(), Step(op="filter_rows", column="City", operator="==", value="x"))
        self.assertEqual((ws["A1"].value, ws["A2"].value), ("City", None))

if __name__ == "__main__":
    unittest.main()
