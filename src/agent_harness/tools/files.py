"""File-reading tools for agent attachments."""

from enum import StrEnum
from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocumentObject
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
                "Read the contents of a file. Returns the text content of the file."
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
                return "\n".join(paragraph.text for paragraph in document.paragraphs)
            elif extension == OfficeDocumentType.EXCEL:
                return self.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file type: {extension}")

        except Exception as error:
            raise ValueError(f"Failed to read file {path}: {error}") from error

    @staticmethod
    def read_excel(file_path: str) -> str:
        """Read cell values from every sheet in an Excel workbook.

        Args:
            file_path: Path to the .xlsx file.

        Returns:
            Sheet names and rows of tab-separated cell values.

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
                for row in sheet.iter_rows(values_only=True):
                    lines.append(
                        "\t".join(
                            "" if value is None else str(object=value) for value in row
                        )
                    )
            return "\n".join(lines)
        finally:
            workbook.close()
