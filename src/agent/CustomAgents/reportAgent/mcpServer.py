from fastmcp import FastMCP
from pydantic import BaseModel, Field

from pathlib import Path
from typing import Literal
from uuid import uuid4
from contextlib import contextmanager
from threading import Lock
from xml.sax.saxutils import escape

import math
import re
import html

# Matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ReportLab
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors

# Microsoft Word
from docx import Document
from docx.shared import Inches


"""
ReportAgent MCP Server:

Provides document generation and data visualization
tools for the ReportAgent using the Model Context Protocol.

Available tools:
    - generate_pdf
    - generate_docx
    - generate_markdown
    - generate_chart

Generated documents support:
    - Titles
    - Sections
    - Paragraphs
    - Tables
    - Charts
    - References

All generated artifacts are stored inside a dedicated
output directory.

The MCP server runs on 127.0.0.1:8003.
"""


mcp = FastMCP("Report Agent Tools")

OUTPUT_DIR = Path("outputs/reports").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHART_LOCK = Lock()

# Data Models
class ReportTable(BaseModel):
    headers: list[str] = Field(
        min_length=1,
        max_length=6
    )

    rows: list[list[str]] = Field(
        max_length=100
    )

class ReportSection(BaseModel):
    heading: str = Field(
        min_length=1,
        max_length=200
    )

    body: str = Field(
        max_length=10000
    )

    table: ReportTable | None = None

# Helper Functions
@contextmanager
def create_artifact(prefix: str, extension: str):
    """
    Creates a uniquely named artifact inside OUTPUT_DIR.

    Exclusive file creation prevents accidental
    overwriting of existing artifacts.

    Incomplete artifacts are removed if generation fails.
    """

    filename = f"{prefix}_{uuid4().hex}.{extension}"
    path = OUTPUT_DIR / filename

    file = path.open("xb")

    try:
        with file:
            yield filename, file

    except Exception:
        path.unlink(missing_ok=True)
        raise


def artifact_result(filename: str, media_type: str) -> dict:
    """
    Returns metadata describing a generated artifact.
    """

    path = OUTPUT_DIR / filename

    return {
        "success": True,
        "filename": filename,
        "relative_path": f"outputs/reports/{filename}",
        "media_type": media_type,
        "size_bytes": path.stat().st_size
    }

def resolve_charts(charts: list[str]) -> list[Path]:
    """
    Resolves generated chart filenames.

    Prevents arbitrary filesystem paths from being
    supplied to document generation tools.
    """

    if len(charts) > 10:
        raise ValueError("Too many charts.")

    paths = []

    for filename in charts:
        if not re.fullmatch(r"chart_[0-9a-f]{32}\.png", filename):
            raise ValueError("Invalid chart filename.")

        path = OUTPUT_DIR / filename

        if path.is_symlink():
            raise ValueError(
                "Symbolic links are not allowed."
            )

        if path.resolve().parent != OUTPUT_DIR:
            raise ValueError("Invalid chart location.")

        if not path.is_file():
            raise ValueError(
                f"Chart does not exist: {filename}"
            )

        paths.append(path)

    return paths

def validate_report_input(title: str, sections: list[ReportSection], references: list[str]) -> None:
    """
    Validates report input and enforces resource limits.
    """
    if not title.strip() or len(title) > 200:
        raise ValueError("Invalid report title.")

    if not sections or len(sections) > 20:
        raise ValueError(
            "Reports must contain between 1 and 20 sections."
        )

    if len(references) > 50:
        raise ValueError("Too many references.")

    for reference in references:
        if len(reference) > 2000:
            raise ValueError(
                "Reference exceeds length limit."
            )

    for section in sections:
        if not section.heading.strip():
            raise ValueError(
                "Section heading cannot be empty."
            )

        if section.table is None:
            continue

        table = section.table

        for header in table.headers:
            if len(header) > 200:
                raise ValueError(
                    "Table header is too long."
                )

        for row in table.rows:
            if len(row) != len(table.headers):
                raise ValueError(
                    "Table row length does not match headers."
                )

            for cell in row:
                if len(cell) > 300:
                    raise ValueError(
                        "Table cell is too long."
                    )


def escape_markdown(text: str) -> str:
    """
    Escapes HTML and Markdown formatting characters
    so externally supplied content is treated as text.
    """

    text = html.escape(text, quote=False)

    return re.sub(
        r"([\\`*_{}\[\]()#+.!|>~-])",
        r"\\\1",
        text
    )

# Chart Generation Tool
@mcp.tool
def generate_chart(title: str, chart_type: Literal["bar", "line", "pie"], labels: list[str], values: list[float], x_label: str = "", y_label: str = "") -> dict:
    """
    Generates a PNG chart from numerical data.

    Supported chart types:
        - bar
        - line
        - pie

    Args:
        title: Chart title.
        chart_type: Type of chart.
        labels: Labels corresponding to numerical values.
        values: Numerical values to visualize.
        x_label: Optional horizontal axis label.
        y_label: Optional vertical axis label.

    Returns:
        Metadata describing the generated PNG file.

    The returned filename can be passed to the PDF,
    DOCX, or Markdown generation tools.
    """

    print(
        "-----------USING CHART GENERATION TOOL-----------"
    )

    if not labels or not values:
        return {
            "error": "Labels and values cannot be empty."
        }

    if len(labels) != len(values):
        return {
            "error": "Labels and values must have equal lengths."
        }

    if len(values) > 40:
        return {
            "error": "Too many data points."
        }

    if any(len(label) > 80 for label in labels):
        return {
            "error": "Chart label is too long."
        }

    if any(len(text) > 200 for text in [title, x_label, y_label]):
        return {
            "error": "Chart title or axis label is too long."
        }

    if not all(
        math.isfinite(value) and abs(value) <= 1e12
        for value in values
    ):
        return {
            "error": "Invalid numerical values."
        }

    if chart_type == "pie":
        if any(value < 0 for value in values):
            return {
                "error": "Pie chart values cannot be negative."
            }

        if sum(values) == 0:
            return {
                "error": "Pie chart values cannot all be zero."
            }

    with CHART_LOCK:

        figure = Figure(figsize=(8, 4.5))
        FigureCanvasAgg(figure)

        ax = figure.add_subplot(111)

        positions = list(range(len(labels)))

        try:
            if chart_type == "bar":
                ax.bar(
                    positions,
                    values,
                    color="steelblue"
                )

            elif chart_type == "line":
                ax.plot(
                    positions,
                    values,
                    marker="o",
                    color="steelblue"
                )

            elif chart_type == "pie":
                ax.pie(
                    values,
                    labels=labels,
                    autopct="%1.1f%%",
                    startangle=90
                )

            else:
                return {
                    "error": "Unsupported chart type."
                }

            if chart_type != "pie":
                ax.set_xticks(
                    positions,
                    labels,
                    rotation=30,
                    ha="right"
                )

                ax.set_xlabel(
                    x_label,
                    usetex=False
                )

                ax.set_ylabel(
                    y_label,
                    usetex=False
                )

                ax.grid(
                    axis="y",
                    alpha=0.3
                )

                ax.set_axisbelow(True)

            ax.set_title(
                title,
                usetex=False
            )

            # Disable external LaTeX execution and math
            # parsing for all chart text, including labels.
            for text in figure.findobj(
                match=lambda obj: isinstance(
                    obj,
                    __import__("matplotlib.text",
                               fromlist=["Text"]).Text
                )
            ):
                text.set_usetex(False)
                text.set_parse_math(False)

            figure.tight_layout()

            with create_artifact("chart", "png") as (filename, file):
                figure.savefig(
                    file,
                    format="png",
                    dpi=150
                )

        except Exception as error:

            return {
                "error": f"Chart generation failed: {error}"
            }

        finally:

            figure.clear()

    return artifact_result(
        filename,
        "image/png"
    )


# PDF Generation Tool
@mcp.tool
def generate_pdf(title: str, sections: list[ReportSection], references: list[str] | None = None, charts: list[str] | None = None) -> dict:
    """
    Generates a formatted PDF report.

    Supports:
        - Document title
        - Section headings
        - Paragraphs
        - Tables
        - Charts
        - References

    Args:
        title: Report title.
        sections: List of structured report sections.
        references: Optional references and source URLs.
        charts: Optional generated chart filenames.

    Returns:
        Metadata describing the generated PDF file.
    """

    print(
        "-----------USING PDF GENERATION TOOL-----------"
    )

    references = references or []
    charts = charts or []

    try:
        validate_report_input(
            title,
            sections,
            references
        )

        chart_paths = resolve_charts(charts)

    except ValueError as error:
        return {"error": str(error)}

    styles = getSampleStyleSheet()

    story = []

    # Report title
    story.append(
        Paragraph(
            escape(title),
            styles["Title"]
        )
    )

    story.append(Spacer(1, 20))

    # Report sections
    for section in sections:

        story.append(
            Paragraph(
                escape(section.heading),
                styles["Heading1"]
            )
        )

        # Section paragraphs
        for paragraph in section.body.split("\n\n"):
            safe_text = escape(paragraph).replace(
                "\n",
                "<br/>"
            )

            story.append(
                Paragraph(
                    safe_text,
                    styles["BodyText"]
                )
            )

            story.append(Spacer(1, 10))

        # Optional section table
        if section.table is not None:

            table_data = [
                [
                    Paragraph(
                        escape(header),
                        styles["BodyText"]
                    )
                    for header in section.table.headers
                ]
            ]

            for row in section.table.rows:
                table_data.append([
                    Paragraph(
                        escape(cell),
                        styles["BodyText"]
                    )
                    for cell in row
                ])

            column_width = (
                480 / len(section.table.headers)
            )

            table = Table(
                table_data,
                colWidths=[
                    column_width
                ] * len(section.table.headers),
                repeatRows=1
            )

            table.setStyle(
                TableStyle([
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.lightblue
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.5,
                        colors.lightgrey
                    ),
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "TOP"
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        8
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        8
                    )
                ])
            )

            story.append(table)
            story.append(Spacer(1, 15))

    # Add generated charts
    if chart_paths:
        story.append(
            Paragraph(
                "Visualizations",
                styles["Heading1"]
            )
        )

        for path in chart_paths:
            story.append(
                Image(
                    str(path),
                    width=448,
                    height=252
                )
            )

            story.append(Spacer(1, 15))

    # Add references
    if references:
        story.append(
            Paragraph(
                "References",
                styles["Heading1"]
            )
        )

        for index, reference in enumerate(references, start=1):
            story.append(
                Paragraph(
                    f"{index}. {escape(reference)}",
                    styles["BodyText"]
                )
            )

            story.append(Spacer(1, 5))

    # Generate the PDF document
    try:
        with create_artifact("report", "pdf") as (filename, file):
            document = SimpleDocTemplate(
                file,
                pagesize=letter,
                title=title,
                author="Report Agent",
                leftMargin=54,
                rightMargin=54
            )

            document.build(story)

    except Exception as error:
        return {
            "error": f"PDF generation failed: {error}"
        }

    return artifact_result(
        filename,
        "application/pdf"
    )


# DOCX Generation Tool
@mcp.tool
def generate_docx(title: str, sections: list[ReportSection], references: list[str] | None = None, charts: list[str] | None = None) -> dict:
    """
    Generates an editable Microsoft Word document.

    Supports:
        - Titles
        - Headings
        - Paragraphs
        - Tables
        - Charts
        - References

    Args:
        title: Report title.
        sections: List of structured report sections.
        references: Optional references and source URLs.
        charts: Optional generated chart filenames.

    Returns:
        Metadata describing the generated DOCX file.
    """

    print(
        "-----------USING DOCX GENERATION TOOL-----------"
    )

    references = references or []
    charts = charts or []

    try:
        validate_report_input(
            title,
            sections,
            references
        )

        chart_paths = resolve_charts(charts)

    except ValueError as error:
        return {"error": str(error)}

    try:
        document = Document()
        document.core_properties.title = title
        document.core_properties.author = "Report Agent"

        # Document title
        document.add_heading(title, level=0)

        # Report sections
        for section in sections:
            document.add_heading(
                section.heading,
                level=1
            )

            for paragraph in section.body.split("\n\n"):
                document.add_paragraph(paragraph)

            # Optional table
            if section.table is not None:

                table = document.add_table(rows=1, cols=len(section.table.headers))
                table.style = "Light Shading Accent 1"

                # Table headers
                header_cells = table.rows[0].cells

                for index, header in enumerate(section.table.headers):
                    header_cells[index].text = header

                # Table rows
                for row in section.table.rows:
                    cells = table.add_row().cells

                    for index, value in enumerate(row):
                        cells[index].text = value

                document.add_paragraph()

        # Add charts
        if chart_paths:

            document.add_heading("Visualizations", level=1)

            for path in chart_paths:
                document.add_picture(str(path), width=Inches(6))

        # Add references
        if references:
            document.add_heading("References", level=1)

            for index, reference in enumerate(references, start=1):
                document.add_paragraph(
                    f"{index}. {reference}"
                )

        # Save document
        with create_artifact("report", "docx") as (filename, file):
            document.save(file)

    except Exception as error:

        return {
            "error": f"DOCX generation failed: {error}"
        }

    return artifact_result(
        filename,
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    )


# Markdown Generation Tool
@mcp.tool
def generate_markdown(title: str, sections: list[ReportSection], references: list[str] | None = None, charts: list[str] | None = None) -> dict:
    """
    Generates a structured Markdown report.

    Suitable for:
        - GitHub documentation
        - Technical reports
        - Research summaries
        - Lightweight documentation

    Args:
        title: Report title.
        sections: List of structured report sections.
        references: Optional references and source URLs.
        charts: Optional generated chart filenames.

    Returns:
        Metadata describing the generated Markdown file.
    """

    print(
        "-----------USING MARKDOWN GENERATION TOOL-----------"
    )

    references = references or []
    charts = charts or []

    try:
        validate_report_input(title, sections, references)
        chart_paths = resolve_charts(charts)

    except ValueError as error:
        return {"error": str(error)}

    content = [
        f"# {escape_markdown(title)}",
        ""
    ]

    # Report sections
    for section in sections:
        content.append(
            f"## {escape_markdown(section.heading)}"
        )

        content.append("")

        content.append(
            escape_markdown(section.body)
        )

        content.append("")

        # Optional table
        if section.table is not None:
            headers = [
                escape_markdown(
                    header.replace("\n", " ")
                )
                for header in section.table.headers
            ]

            content.append(
                "| " + " | ".join(headers) + " |"
            )

            content.append(
                "| "
                + " | ".join(["---"] * len(headers))
                + " |"
            )

            for row in section.table.rows:

                cells = [
                    escape_markdown(
                        cell.replace("\n", " ")
                    )
                    for cell in row
                ]

                content.append(
                    "| " + " | ".join(cells) + " |"
                )

            content.append("")

    # Add charts
    if chart_paths:

        content.append("## Visualizations")
        content.append("")

        for index, path in enumerate(chart_paths, start=1):
            content.append(
                f"![Chart {index}]({path.name})"
            )

            content.append("")

    # Add references
    if references:

        content.append("## References")
        content.append("")

        for index, reference in enumerate(references, start=1):
            content.append(
                f"{index}. {escape_markdown(reference)}"
            )

    # Save Markdown document
    try:
        with create_artifact("report", "md") as (
            filename,
            file
        ):

            file.write(
                "\n".join(content).encode("utf-8")
            )

    except Exception as error:

        return {
            "error": f"Markdown generation failed: {error}"
        }

    return artifact_result(
        filename,
        "text/markdown"
    )


# MCP Server
def main():

    print("Report Agent MCP Server is running")
    print(f"Output directory: {OUTPUT_DIR}")

    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8003
    )

if __name__ == "__main__":
    main()