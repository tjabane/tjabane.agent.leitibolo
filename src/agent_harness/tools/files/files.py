"""File-reading tools for agent attachments."""

from codecs import BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from collections.abc import Iterable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocumentObject
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from openpyxl.workbook.workbook import Workbook
from openpyxl.worksheet._read_only import ReadOnlyWorksheet
from openpyxl.worksheet.worksheet import Worksheet
from pptx import Presentation
from pptx.presentation import Presentation as PresentationObject
from pptx.shapes.autoshape import Shape
from pptx.shapes.base import BaseShape
from pptx.shapes.graphfrm import GraphicFrame
from pptx.shapes.group import GroupShape
from pptx.slide import Slide
from pptx.table import _Cell, _Row

from agent_harness.agent.tool import Tool, ToolDefinition


class OfficeDocumentType(StrEnum):
    """File extensions for the supported Office document types."""

    WORD = ".docx"
    EXCEL = ".xlsx"
    POWERPOINT = ".pptx"


class FileReaderTool(Tool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="file_reader",
            description=(
                "Read .txt, .py, .docx, .xlsx, or .pptx files. Python source is "
                "read as text without execution. Preserves plain-text "
                "whitespace and line endings. Returns Word paragraphs and tables, "
                "Excel sheet values and cell fill colors with coordinates, or "
                "PowerPoint text and tables grouped by numbered slides."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "The path to the file to read.",
                    },
                },
                "required": ["file_path"],
                "additionalProperties": False,
            },
        )

    def execute(self, **kwargs: Any) -> str:
        """Read a plain-text file or supported Office document.

        Args:
            **kwargs: Tool arguments containing the document's file_path.

        Returns:
            The file contents as text.

        Raises:
            FileNotFoundError: If the path does not point to an existing file.
            TypeError: If file_path is missing or unexpected arguments are supplied.
            ValueError: If the file type is unsupported or the document cannot be read.
        """
        if set(kwargs) != {"file_path"}:
            raise TypeError("file_reader expects exactly one argument: file_path.")
        file_path: object = kwargs["file_path"]
        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("File path must be nonempty text.")
        path: Path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        try:
            extension: str = path.suffix.lower()
            match extension:
                case OfficeDocumentType.WORD:
                    return self.read_word(file_path)
                case OfficeDocumentType.EXCEL:
                    return self.read_excel(file_path)
                case OfficeDocumentType.POWERPOINT:
                    return self.read_powerpoint(file_path)
                case ".txt" | ".py":
                    return self.read_text(file_path)
                case _:
                    raise ValueError(f"Unsupported file type: {extension}")

        except Exception as error:
            raise ValueError(f"Failed to read file {path}: {error}") from error

    @staticmethod
    def read_word(file_path: str) -> str:
        """Read Word paragraphs and tables in document order.

        Args:
            file_path: Path to the .docx file.

        Returns:
            Paragraph text and tab-separated table rows in document order.

        Raises:
            OSError: If the document cannot be read.
            ValueError: If the file is not a valid Word document.
        """
        document: DocumentObject = Document(docx=file_path)
        return "\n".join(
            block.text
            if isinstance(block, Paragraph)
            else "\n".join(
                "\t".join(cell.text for cell in row.cells) for row in block.rows
            )
            for block in document.iter_inner_content()
        )

    @staticmethod
    def read_text(file_path: str) -> str:
        """Read Unicode text without changing spaces, tabs, or line endings.

        Args:
            file_path: Path to a UTF-8 text file, or UTF-16/32 file with a BOM.

        Returns:
            Original text with any Unicode byte-order mark removed.

        Raises:
            OSError: If the file cannot be read.
            UnicodeDecodeError: If its contents cannot be decoded.
        """
        data: bytes = Path(file_path).read_bytes()
        encoding: str = "utf-8-sig"
        if data.startswith((BOM_UTF32_LE, BOM_UTF32_BE)):
            encoding = "utf-32"
        elif data.startswith((BOM_UTF16_LE, BOM_UTF16_BE)):
            encoding = "utf-16"
        return data.decode(encoding)

    @staticmethod
    def read_powerpoint(file_path: str) -> str:
        """Read text and tables from a presentation in slide order.

        Args:
            file_path: Path to a .pptx file.

        Returns:
            Numbered slides containing text and tab-separated table rows in
            shape order, including text inside nested groups. Empty slides
            retain their slide numbers. Images and speaker notes are omitted.

        Raises:
            OSError: If the presentation cannot be read.
            ValueError: If the presentation has invalid content.
        """
        presentation: PresentationObject = Presentation(file_path)
        lines: list[str] = []
        number: int
        slide: Slide
        for number, slide in enumerate(presentation.slides, start=1):
            lines.append(f"Slide: {number}")
            lines.extend(FileReaderTool._powerpoint_text(slide.shapes))
        return "\n".join(lines)

    @staticmethod
    def _powerpoint_text(shapes: Iterable[BaseShape]) -> Iterator[str]:
        """Extract shape text recursively in stored presentation order.

        Args:
            shapes: Slide shapes or the children of a group shape.

        Yields:
            Nonempty text frames and tab-separated rows of visible table cells.
        """
        shape: BaseShape
        for shape in shapes:
            if isinstance(shape, GroupShape):
                yield from FileReaderTool._powerpoint_text(shape.shapes)
            elif isinstance(shape, GraphicFrame) and shape.has_table:
                row: _Row
                for row in shape.table.rows:
                    cell: _Cell
                    values: list[str] = []
                    for cell in row.cells:
                        values.append("" if cell.is_spanned else cell.text)
                    yield "\t".join(values)
            elif isinstance(shape, Shape) and shape.text:
                yield shape.text

    @staticmethod
    def read_excel(file_path: str) -> str:
        """Read cell values and explicit fill colors from every Excel sheet.

        Args:
            file_path: Path to the .xlsx file.

        Returns:
            Sheet names, tab-separated cell values, and coordinates of colored cells.
            RGB fill colors use the workbook's ARGB representation. Theme and
            indexed colors retain their stored identifiers and tint.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        workbook: Workbook = load_workbook(
            filename=file_path, read_only=True, data_only=True
        )
        try:
            lines: list[str] = []
            sheet: Worksheet | ReadOnlyWorksheet
            row: tuple[Any, ...]
            for sheet in workbook.worksheets:
                lines.append(f"Sheet: {sheet.title}")
                fills: list[str] = []
                cell: Any
                for row in sheet.iter_rows():
                    lines.append(
                        "\t".join(
                            "" if cell.value is None else str(cell.value)
                            for cell in row
                        )
                    )
                    for cell in row:
                        if cell.fill is not None and cell.fill.patternType is not None:
                            fills.append(
                                f"{cell.coordinate}: {cell.fill.patternType}; "
                                f"foreground={cell.fill.fgColor.type}:"
                                f"{cell.fill.fgColor.value}; "
                                f"tint={cell.fill.fgColor.tint}; "
                                f"background={cell.fill.bgColor.type}:"
                                f"{cell.fill.bgColor.value}"
                            )
                if fills:
                    lines.append("Cell fills (RGB values are ARGB):")
                    lines.extend(fills)
            return "\n".join(lines)
        finally:
            workbook.close()
