"""Unit tests for file-reading tools."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

from docx import Document
from docx.document import Document as DocumentObject
from docx.table import Table
from openpyxl import Workbook
from openpyxl.styles import PatternFill
from openpyxl.worksheet.worksheet import Worksheet
from pptx import Presentation
from pptx.presentation import Presentation as PresentationObject
from pptx.shapes.autoshape import Shape
from pptx.shapes.group import GroupShape
from pptx.slide import Slide
from pptx.table import Table as PowerPointTable
from pptx.util import Inches

from agent_harness.tools.files import FileReaderTool


class FileReaderToolTests(unittest.TestCase):
    """Tests for the file reader tool."""

    def test_python_source_is_read_without_execution(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "example.py"
            source: str = "raise RuntimeError('must never execute')"
            path.write_text(source, encoding="utf-8")
            self.assertEqual(FileReaderTool().execute(file_path=str(path)), source)

    def test_plain_text_preserves_unicode_whitespace_and_line_endings(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "road.txt"
            content: str
            for content in ("", "  A---B  \r\n\t|    |\n  café  \r\n\r\n"):
                with self.subTest(content=content):
                    path.write_bytes(content.encode("utf-8"))
                    self.assertEqual(
                        FileReaderTool().execute(file_path=str(path)), content
                    )

    def test_plain_text_supports_unicode_byte_order_marks(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "unicode.txt"
            content: str = "  café\t東京\r\n"
            encoding: str
            for encoding in ("utf-8-sig", "utf-16", "utf-32"):
                with self.subTest(encoding=encoding):
                    path.write_bytes(content.encode(encoding))
                    self.assertEqual(
                        FileReaderTool().execute(file_path=str(path)), content
                    )

    def test_invalid_text_encoding_raises_value_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "invalid.txt"
            path.write_bytes(b"\xffnot UTF-8")
            with self.assertRaisesRegex(ValueError, "Failed to read file"):
                FileReaderTool().execute(file_path=str(path))

    def test_powerpoint_text_and_tables_are_grouped_by_slide(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "slides.pptx"
            presentation: PresentationObject = Presentation()
            slide: Slide = presentation.slides.add_slide(presentation.slide_layouts[0])
            title: Shape = slide.shapes.title
            title.text = "Overview"
            slide.placeholders[1].text = "First paragraph\nSecond paragraph"
            table: PowerPointTable = slide.shapes.add_table(
                2, 2, Inches(1), Inches(2), Inches(4), Inches(1)
            ).table
            table.cell(0, 0).text = "Name"
            table.cell(0, 1).text = "Count"
            table.cell(1, 0).text = "café"
            table.cell(1, 1).text = "2"
            presentation.slides.add_slide(presentation.slide_layouts[6])
            slide = presentation.slides.add_slide(presentation.slide_layouts[6])
            textbox: Shape = slide.shapes.add_textbox(
                Inches(1), Inches(1), Inches(3), Inches(1)
            )
            textbox.text = "Final slide"
            presentation.save(path)
            self.assertEqual(
                FileReaderTool().execute(file_path=str(path)),
                "Slide: 1\nOverview\nFirst paragraph\nSecond paragraph\n"
                "Name\tCount\ncafé\t2\nSlide: 2\nSlide: 3\nFinal slide",
            )

    def test_powerpoint_reads_nested_groups_once_in_shape_order(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "groups.pptx"
            presentation: PresentationObject = Presentation()
            slide: Slide = presentation.slides.add_slide(presentation.slide_layouts[6])
            group: GroupShape = slide.shapes.add_group_shape()
            textbox: Shape = group.shapes.add_textbox(0, 0, Inches(2), Inches(1))
            textbox.text = "Grouped text"
            nested: GroupShape = group.shapes.add_group_shape()
            textbox = nested.shapes.add_textbox(0, 0, Inches(2), Inches(1))
            textbox.text = "Nested text"
            textbox = slide.shapes.add_textbox(0, 0, Inches(2), Inches(1))
            textbox.text = "After group"
            presentation.save(path)
            self.assertEqual(
                FileReaderTool().execute(file_path=str(path)),
                "Slide: 1\nGrouped text\nNested text\nAfter group",
            )

    def test_powerpoint_merged_table_cells_preserve_columns(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "merged.pptx"
            presentation: PresentationObject = Presentation()
            slide: Slide = presentation.slides.add_slide(presentation.slide_layouts[6])
            table: PowerPointTable = slide.shapes.add_table(
                2, 2, 0, 0, Inches(4), Inches(2)
            ).table
            table.cell(0, 0).merge(table.cell(0, 1))
            table.cell(0, 0).text = "Merged heading"
            table.cell(1, 0).text = "Alice"
            table.cell(1, 1).text = "Bob"
            presentation.save(path)
            self.assertEqual(
                FileReaderTool().execute(file_path=str(path)),
                "Slide: 1\nMerged heading\t\nAlice\tBob",
            )

    def test_corrupt_powerpoint_file_raises_value_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "corrupt.pptx"
            path.write_bytes(b"Not a PowerPoint presentation")
            with self.assertRaisesRegex(ValueError, "Failed to read file"):
                FileReaderTool().execute(file_path=str(path))

    def test_word_tables_are_returned_in_document_order(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "assignments.docx"
            document: DocumentObject = Document()
            document.add_paragraph("Before the table")
            table: Table = document.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Giver"
            table.cell(0, 1).text = "Recipient"
            table.cell(1, 0).text = "Alice"
            table.cell(1, 1).text = "Bob"
            document.add_paragraph("After the table")
            document.save(file_path)

            self.assertEqual(
                FileReaderTool().execute(file_path=str(file_path)),
                "Before the table\nGiver\tRecipient\nAlice\tBob\nAfter the table",
            )

    def test_excel_colors_preserve_coordinates_of_empty_cells(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "colored.xlsx"
            workbook: Workbook = Workbook()
            worksheet: Worksheet = workbook["Sheet"]
            worksheet["B2"].fill = PatternFill("solid", fgColor="FF00FF00")
            worksheet["D3"].fill = PatternFill("solid", fgColor="FFFF0000")
            workbook.save(file_path)
            workbook.close()

            contents: str = FileReaderTool().execute(file_path=str(file_path))

            self.assertIn("B2: solid; foreground=rgb:FF00FF00", contents)
            self.assertIn("D3: solid; foreground=rgb:FFFF0000", contents)
            self.assertNotIn("A1: solid", contents)

    def test_missing_or_unexpected_arguments_raise_type_error(self) -> None:
        tool: FileReaderTool = FileReaderTool()
        arguments: dict[str, Any]
        for arguments in ({}, {"file_path": "document.docx", "extra": True}):
            with self.subTest(arguments=arguments), self.assertRaises(TypeError):
                tool.execute(**arguments)

    def test_invalid_file_path_raises_value_error(self) -> None:
        tool: FileReaderTool = FileReaderTool()
        file_path: object
        for file_path in (None, 123, "", "   "):
            with self.subTest(file_path=file_path):
                with self.assertRaisesRegex(
                    ValueError, "File path must be nonempty text"
                ):
                    tool.execute(file_path=file_path)

    def test_reads_cell_contents_from_excel_file(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "spreadsheet.xlsx"
            workbook: Workbook = Workbook()
            worksheet: Worksheet = workbook["Sheet"]
            worksheet.append(["Item", "Quantity"])
            worksheet.append(["Notebook", 42])
            worksheet.append([None, 0, False])
            second_sheet: Worksheet = workbook.create_sheet("Notes")
            second_sheet.append(["Café", "In stock"])
            workbook.save(file_path)
            workbook.close()
            tool: FileReaderTool = FileReaderTool()

            contents: str = tool.execute(file_path=str(file_path))

            self.assertEqual(
                contents,
                "Sheet: Sheet\nItem\tQuantity\t\nNotebook\t42\t\n\t0\tFalse\n"
                "Sheet: Notes\nCafé\tIn stock",
            )

    def test_document_opening_error_raises_value_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "document.docx"
            file_path.touch()
            tool: FileReaderTool = FileReaderTool()
            open_document: Mock

            with patch(
                "agent_harness.tools.files.files.Document",
                side_effect=RuntimeError("Document could not be opened"),
            ) as open_document:
                with self.assertRaisesRegex(
                    ValueError, r"Failed to read file .*: Document could not be opened"
                ):
                    tool.execute(file_path=str(file_path))

            open_document.assert_called_once_with(docx=str(file_path))

    def test_reads_text_from_word_document(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "document.docx"
            document: DocumentObject = Document()
            document.add_paragraph("First paragraph of the document.")
            document.add_paragraph("Second paragraph with Unicode: café.")
            document.save(file_path)
            tool: FileReaderTool = FileReaderTool()

            contents: str = tool.execute(file_path=str(file_path))

            self.assertIsInstance(contents, str)
            self.assertIn("First paragraph of the document.", contents)
            self.assertIn("Second paragraph with Unicode: café.", contents)

    def test_nonexistent_file_raises_file_not_found_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            missing_path: Path = Path(directory) / "missing.docx"
            tool: FileReaderTool = FileReaderTool()

            with self.assertRaises(FileNotFoundError):
                tool.execute(file_path=str(missing_path))

    def test_unsupported_file_type_raises_value_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "legacy.ppt"
            file_path.write_bytes(b"Legacy PowerPoint file")
            tool: FileReaderTool = FileReaderTool()

            with self.assertRaisesRegex(ValueError, r"Unsupported file type: \.ppt"):
                tool.execute(file_path=str(file_path))

    def test_corrupt_excel_file_raises_value_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "corrupt.xlsx"
            file_path.write_bytes(b"Not an Excel workbook")
            tool: FileReaderTool = FileReaderTool()

            with self.assertRaisesRegex(ValueError, "Failed to read file"):
                tool.execute(file_path=str(file_path))

    def test_uppercase_office_extensions_are_supported(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            word_path: Path = Path(directory) / "document.DOCX"
            document: DocumentObject = Document()
            document.add_paragraph("Word content")
            document.save(word_path)
            excel_path: Path = Path(directory) / "spreadsheet.XLSX"
            workbook: Workbook = Workbook()
            worksheet: Worksheet = workbook["Sheet"]
            worksheet.append(["Excel content"])
            workbook.save(excel_path)
            workbook.close()
            text_path: Path = Path(directory) / "notes.TXT"
            text_path.write_bytes(b"Text content\r\n")
            powerpoint_path: Path = Path(directory) / "slides.PPTX"
            presentation: PresentationObject = Presentation()
            slide: Slide = presentation.slides.add_slide(presentation.slide_layouts[0])
            title: Shape = slide.shapes.title
            title.text = "PowerPoint content"
            presentation.save(powerpoint_path)
            tool: FileReaderTool = FileReaderTool()
            file_path: Path
            expected: str

            for file_path, expected in (
                (word_path, "Word content"),
                (excel_path, "Sheet: Sheet\nExcel content"),
                (text_path, "Text content\r\n"),
                (powerpoint_path, "Slide: 1\nPowerPoint content"),
            ):
                with self.subTest(extension=file_path.suffix):
                    self.assertEqual(tool.execute(file_path=str(file_path)), expected)

    def test_workbook_is_closed_when_reading_fails(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            file_path: Path = Path(directory) / "spreadsheet.xlsx"
            file_path.touch()
            worksheet: Mock = Mock()
            worksheet.title = "Sheet"
            worksheet.iter_rows.side_effect = RuntimeError("Cells could not be read")
            workbook: Mock = Mock()
            workbook.worksheets = [worksheet]
            tool: FileReaderTool = FileReaderTool()

            with patch(
                "agent_harness.tools.files.files.load_workbook", return_value=workbook
            ):
                with self.assertRaisesRegex(
                    ValueError, r"Failed to read file .*: Cells could not be read"
                ):
                    tool.execute(file_path=str(file_path))

            workbook.close.assert_called_once_with()
