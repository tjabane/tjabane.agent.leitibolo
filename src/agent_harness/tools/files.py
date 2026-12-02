"""File-reading tools for agent attachments."""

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

from agent_harness.agent.tool import Tool, ToolDefinition


class OfficeDocumentType(StrEnum):
    """File extensions for the supported Office document types."""

    WORD = ".docx"
    EXCEL = ".xlsx"


class FileReaderTool(Tool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="file_reader",
            description=(
                "Read a Word or Excel file. Returns Word paragraphs and tables, "
                "or Excel sheet values and cell fill colors with coordinates."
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
        """Read a supported Office document.

        Args:
            **kwargs: Tool arguments containing the Office document's file_path.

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
            if extension == OfficeDocumentType.WORD:
                document: DocumentObject = Document(docx=file_path)
                return "\n".join(
                    block.text
                    if isinstance(block, Paragraph)
                    else "\n".join(
                        "\t".join(cell.text for cell in row.cells) for row in block.rows
                    )
                    for block in document.iter_inner_content()
                )
            elif extension == OfficeDocumentType.EXCEL:
                return self.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file type: {extension}")

        except Exception as error:
            raise ValueError(f"Failed to read file {path}: {error}") from error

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
