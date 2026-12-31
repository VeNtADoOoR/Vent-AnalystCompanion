"""Write cleaned data back into a copy of the uploaded workbook, keeping its design."""
import posixpath
import re
from bisect import bisect_left
from copy import copy
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import openpyxl
import pandas as pd
from openpyxl.cell.cell import MergedCell
from openpyxl.utils import get_column_letter, range_boundaries

from formula import unit_column
from transform import heading_rows

# Bigger sheets would take minutes and gigabytes of memory to rewrite.
MAX_SHEET_BYTES = 50_000_000


def track_columns(sources: dict, steps) -> dict:
    """Follow renames, so each current column still knows its original column.

    A key like ("format", "Profit") names the original column whose number format suits
    a calculated column.
    """
    sources = dict(sources)
    for step in steps:
        if step.op == "rename":
            for old, new in ((step.column, step.new_name),
                             (("format", step.column), ("format", step.new_name))):
                if old in sources:
                    sources[new] = sources.pop(old)
        elif step.op in ("drop_columns", "one_hot"):
            sources.pop(step.column, None)
            sources.pop(("format", step.column), None)
        elif step.op == "calculate":
            names = {key if isinstance(key, str) else key[1] for key in sources}
            try:
                unit = unit_column(step.formula, names)
            except ValueError:   # uses a column that has no original format
                unit = None
            original = sources.get(("format", unit), sources.get(unit))
            sources.pop(("format", step.column), None)
            if original:
                sources["format", step.column] = original
    return sources


# --- What the file contains, read without opening the whole workbook ---

def _relations(archive, part):
    folder, name = posixpath.split(part)
    path = f"{folder}/_rels/{name}.rels"
    if path not in archive.namelist():
        return {}
    return {r.get("Id"): (r.get("Type").rsplit("/", 1)[-1],
                          posixpath.normpath(posixpath.join("/", folder, r.get("Target"))).lstrip("/"))
            for r in ElementTree.fromstring(archive.read(path)) if r.get("TargetMode") != "External"}


def inspect_workbook(data: bytes, sheet: str | int = 0, header: int = 1) -> dict:
    """Describe the design, or say why the download has to be a plain CSV."""
    try:
        return _inspect(data, sheet, header)
    except Exception:
        return {"csv_only": "This workbook's design could not be read"}


def _inspect(data, sheet, header) -> dict:
    """Find what may not survive, in the sheet being cleaned and the others."""
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        size = sum(i.file_size for i in archive.infolist() if "/worksheets/" in i.filename)
        if size > MAX_SHEET_BYTES:
            return {"csv_only": "This workbook is too large to keep its design"}

        relations = _relations(archive, "xl/workbook.xml")
        sheets = []
        for node in ElementTree.fromstring(archive.read("xl/workbook.xml")).iter():
            if node.tag.endswith("}sheet"):
                rel_id = next(v for k, v in node.attrib.items() if k.endswith("}id"))
                kind, path = relations[rel_id]
                if kind == "worksheet":
                    sheets.append((node.get("name"), path))
        name, cleaned = sheets[sheet] if isinstance(sheet, int) else (sheet, dict(sheets)[sheet])
        xml = archive.read(cleaned)
        others = [archive.read(path) for _, path in sheets if path != cleaned]
        parts = list(_relations(archive, cleaned).values())
        kinds = {kind for kind, _ in parts}
        tables = [ElementTree.fromstring(archive.read(path)).get("ref")
                  for kind, path in parts if kind == "table"]
        drawings = [archive.read(n) for n in names if re.match(r"xl/drawings/[^/]+\.xml$", n)]

    def has(tag, text=xml):
        return re.search(rb"<(?:\w+:)?" + tag + rb"[ />]", text) is not None

    escaped = name.replace("&", "&amp;").replace("'", "''").encode()
    merged = re.findall(rb"<(?:\w+:)?mergeCell [^>]*ref=\"([^\"]+)\"", xml)
    return {
        "header": header,
        "formulas": has(b"f"),
        # Titles above the table are left alone
        "merged": any(range_boundaries(ref.decode())[3] >= header for ref in merged),
        "rules": has(b"conditionalFormatting") or has(b"dataValidation"),
        "notes": has(b"hyperlink") or "comments" in kinds,
        "tables": tables,
        "linked": any(re.search(rb"<(?:\w+:)?f[^>]*>[^<]*" + re.escape(escaped) + rb"'?!", x)
                      for x in others),
        "charts": any("/charts/" in n for n in names),
        "pictures": any("/media/" in n for n in names),
        "unsupported": (any(has(b"sp", d) or has(b"grpSp", d) for d in drawings)
                        or any("/slicers/" in n for n in names)
                        or any(b"sparklineGroup" in x for x in [xml, *others])),
    }


def _spans_data(ref, width, header):
    left, top, right, _ = range_boundaries(ref)
    return (left, top, right) == (1, header, width)


def _layout(original, df, sources):
    """Original row and column position of everything kept (None for new columns)."""
    positions = {name: i for i, name in enumerate(original.columns)}
    columns = [positions[sources[c]] if c in sources else None for c in df.columns]
    return (list(df.index), columns, df.index.equals(original.index),
            columns == list(range(len(original.columns))))


def design_warnings(design: dict, original, df, sources) -> list[str]:
    if "csv_only" in design:
        return [design["csv_only"] + ", so the download is a plain CSV."]
    _, _, same_rows, same_columns = _layout(original, df, sources)
    moved = not (same_rows and same_columns)
    checks = [
        (design["formulas"], "formulas in the cleaned sheet are replaced by their values"),
        (design["linked"] and moved, "formulas on other sheets may point to the wrong cells"),
        (design["merged"] and moved, "merged cells are split"),
        (design["rules"] and not same_columns, "colour rules and dropdown lists are removed"),
        (design["rules"] and same_columns and not same_rows,
         "colour rules and dropdown lists may cover different rows"),
        (design["notes"] and moved, "links and comments in the cleaned sheet are removed"),
        (moved and any(not _spans_data(ref, len(original.columns), design["header"]) for ref in design["tables"]),
         "Excel tables that cover only part of the data are removed"),
        (design["charts"], "charts may look different or show different data"),
        (design["pictures"] and moved, "pictures don't move with their rows"),
        (design["unsupported"], "shapes, slicers and sparklines are removed"),
    ]
    return [text for found, text in checks if found]


# --- Writing the file ---

def _write(cell, value):
    cell.value = value
    if isinstance(value, str):
        if cell.data_type != "s":
            cell.data_type = "s"   # text such as "=A1" must not become a formula
    elif isinstance(value, (int, float)) and cell.number_format == "@":
        cell.number_format = "General"


def _format_filled(ws, column, values, rows, original, position, header):
    """Show newly filled numbers and dates like the nearest original value.

    Only values under the same section heading count, because sections can use
    different formats, such as one currency per country.
    """
    had_value = original.iloc[:, position].notna().tolist()
    sections = heading_rows(original, original.columns[position]).cumsum().tolist()
    known = {}   # section -> [(original row, format)], in original order
    for r, row in sorted(enumerate(rows, start=header + 1), key=lambda pair: pair[1]):
        if had_value[row]:
            known.setdefault(sections[row], []).append((row, ws.cell(r, column).number_format))
    for r, (row, value) in enumerate(zip(rows, values), start=header + 1):
        near = known.get(sections[row])
        if had_value[row] or not near or value is None or isinstance(value, str):
            continue
        cell = ws.cell(r, column)
        if cell.number_format == "General" and not isinstance(cell, MergedCell):
            i = bisect_left(near, (row,))
            cell.number_format = min(near[max(i - 1, 0):i + 1], key=lambda k: abs(k[0] - row))[1]


def _values(col):
    values = col.astype(object).where(col.notna(), None).tolist()
    if isinstance(col.dtype, pd.DatetimeTZDtype):
        values = [v and v.tz_localize(None) for v in values]
    return [str(v) if v in (float("inf"), float("-inf")) else v for v in values]


def _fit_tables(ws, width, height, same_columns, moved, old_width, header):
    for table in list(ws.tables.values()):
        if _spans_data(table.ref, old_width, header) and table.headerRowCount != 0:
            table.ref = f"A{header}:{get_column_letter(width)}{max(height, header + 1)}"
            table.totalsRowCount = None
            table.totalsRowShown = None
            if table.autoFilter:
                table.autoFilter.ref = table.ref
                if not same_columns:
                    table.autoFilter.filterColumn = []
            table.sortState = None
            table.tableColumns = []   # openpyxl rebuilds these from the header cells
        elif moved:
            del ws.tables[table.name]


def export_excel(data: bytes, original: pd.DataFrame, df: pd.DataFrame, sources: dict,
                 sheet: str | int = 0, header: int = 1) -> bytes:
    """Rows keep their style because cleaning steps preserve the original row index.

    `header` is the row with the column names; everything above it is left untouched.
    """
    wb = openpyxl.load_workbook(BytesIO(data))
    ws = wb.worksheets[sheet] if isinstance(sheet, int) else wb[sheet]
    rows, columns, same_rows, same_columns = _layout(original, df, sources)
    moved = not (same_rows and same_columns)
    old_width, width, height = len(original.columns), len(df.columns), header + len(df)
    source_rows = [header, *(header + 1 + r for r in rows)]

    # A new column copies the look of the column before it
    looks, last = [], 0
    for position in columns:
        last = last if position is None else position
        looks.append(last)

    # Number formats for calculated columns, read before anything moves
    positions = {name: i for i, name in enumerate(original.columns)}
    formats = {name: [ws.cell(r, positions[sources["format", name]] + 1).number_format
                      for r in source_rows[1:]]
               for name in df.columns if ("format", name) in sources}

    headers = []
    for name, position in zip(df.columns, columns):
        old = ws.cell(header, position + 1).value if position is not None else None
        unchanged = position is not None and name == original.columns[position]
        # pandas invents names like "Unnamed: 3" for blank headers; keep those blank
        headers.append(old if unchanged and not str(old).startswith("=") else name)

    if moved:
        for merged in list(ws.merged_cells.ranges):
            if merged.max_row >= header:
                ws.unmerge_cells(str(merged))
        for row in ws.iter_rows(min_row=header):
            for cell in row:
                cell.comment = None
                cell.hyperlink = None
        ws._hyperlinks = [h for h in ws._hyperlinks if range_boundaries(h.ref)[1] < header]
        if not same_columns:
            ws.conditional_formatting = type(ws.conditional_formatting)()
            ws.data_validations.dataValidation = []
            ws.auto_filter.filterColumn = []

        styles = {(cell.row, cell.column): cell._style
                  for row in ws.iter_rows(min_row=header, max_col=old_width) for cell in row if cell.has_style}
        old_rows = {r: (d.height, d.hidden, d.outlineLevel, d._style)
                    for r, d in ws.row_dimensions.items()}
        old_columns = {}
        for letter, d in ws.column_dimensions.items():
            first = d.min or openpyxl.utils.column_index_from_string(letter)
            for i in range(first, min(d.max or first, old_width) + 1):
                old_columns[i] = d

        if ws.max_row > height:
            ws.delete_rows(height + 1, ws.max_row - height)
        for r, c in [key for key in ws._cells if key[0] >= header and key[1] > width]:
            del ws._cells[r, c]

        for r in [r for r in ws.row_dimensions if r >= header]:
            del ws.row_dimensions[r]
        for new, old in enumerate(source_rows, start=header):
            if old in old_rows:
                d = ws.row_dimensions[new]
                d.height, d.hidden, d.outlineLevel, d._style = old_rows[old]
        if not same_columns:
            ws.column_dimensions.clear()
            for new, look in enumerate(looks, start=1):
                if look + 1 in old_columns:
                    d = copy(old_columns[look + 1])
                    d.index, d.min, d.max = get_column_letter(new), new, new
                    ws.column_dimensions[d.index] = d

    # Refit the sheet's filter buttons to the new size
    if ws.auto_filter.ref and moved:
        left, top, right, _ = range_boundaries(ws.auto_filter.ref)
        ws.auto_filter.ref = (f"{get_column_letter(min(left, width))}{top}:"
                              f"{get_column_letter(min(right, width))}{max(height, top)}")

    for c, name in enumerate(df.columns):
        values = [headers[c], *_values(df.iloc[:, c])]
        for r, (value, source_row) in enumerate(zip(values, source_rows), start=header):
            cell = ws.cell(r, c + 1)
            if isinstance(cell, MergedCell):
                continue
            if moved:
                style = styles.get((source_row, looks[c] + 1))
                cell._style = copy(style) if style is not None else type(cell._style)()
                if columns[c] is None and r > header:
                    cell.number_format = "General"
            _write(cell, value)
            if (name in formats and r > header and isinstance(value, float)
                    and cell.number_format == "General"):
                cell.number_format = formats[name][r - header - 1]
        if columns[c] is not None:
            _format_filled(ws, c + 1, values[1:], rows, original, columns[c], header)

    _fit_tables(ws, width, height, same_columns, moved, old_width, header)
    output = BytesIO()
    wb.save(output)
    return output.getvalue()
