"""PDF report generation service using ReportLab."""

from io import BytesIO
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

from app.schemas.research_state import ResearchState

_URL_BREAK_RE = re.compile(r"([/?&=_\-])")


class _NumberedCanvas(canvas.Canvas):
    """Canvas subclass rendering subtle footer page numbers ('Page X of Y') on every page."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_page_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_page_footer(self, total_pages: int) -> None:
        page_num = self._pageNumber
        width, _ = LETTER
        self.saveState()
        self.setStrokeColor(colors.HexColor("#E4E4E7"))
        self.setLineWidth(0.5)
        self.line(0.75 * inch, 0.62 * inch, width - 0.75 * inch, 0.62 * inch)
        self.setFont("Helvetica", 8.5)
        self.setFillColor(colors.HexColor("#71717A"))
        self.drawString(0.75 * inch, 0.45 * inch, "AI Research Assistant")
        self.drawRightString(
            width - 0.75 * inch,
            0.45 * inch,
            f"Page {page_num} of {total_pages}",
        )
        self.restoreState()


def _escape_text(value: str | None) -> str:
    """XML-escape text for safe ReportLab Paragraph rendering."""
    if not value:
        return ""
    return escape(str(value)).replace("\n", "<br/>")


def _wrappable_url_markup(url: str) -> str:
    """Create a clickable <a> link whose visible text wraps cleanly on long URLs."""
    safe_href = escape(url.strip(), {'"': "&quot;"})
    # Insert zero-width spaces after punctuation so ReportLab wraps arbitrarily long URLs.
    wrappable_display = _URL_BREAK_RE.sub(r"\1&#8203;", escape(url.strip()))
    return f'<a href="{safe_href}" color="#1D4ED8"><u>{wrappable_display}</u></a>'


class PDFReportService:
    """Generates clean, multi-page, citation-grounded PDF reports from ResearchState."""

    def __init__(self) -> None:
        base_styles = getSampleStyleSheet()
        self.styles = {
            "title": ParagraphStyle(
                "ReportTitle",
                parent=base_styles["Title"],
                fontName="Helvetica-Bold",
                fontSize=20,
                leading=25,
                textColor=colors.HexColor("#18181B"),
                spaceAfter=6,
                alignment=0,
            ),
            "meta": ParagraphStyle(
                "ReportMeta",
                parent=base_styles["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=13,
                textColor=colors.HexColor("#52525B"),
                spaceAfter=12,
            ),
            "h1": ParagraphStyle(
                "SectionHeading",
                parent=base_styles["Heading2"],
                fontName="Helvetica-Bold",
                fontSize=13,
                leading=17,
                textColor=colors.HexColor("#18181B"),
                spaceBefore=14,
                spaceAfter=6,
            ),
            "h2": ParagraphStyle(
                "SubHeading",
                parent=base_styles["Heading3"],
                fontName="Helvetica-Bold",
                fontSize=10.5,
                leading=14,
                textColor=colors.HexColor("#27272A"),
                spaceBefore=8,
                spaceAfter=3,
            ),
            "body": ParagraphStyle(
                "ReportBody",
                parent=base_styles["Normal"],
                fontName="Helvetica",
                fontSize=10,
                leading=14.5,
                textColor=colors.HexColor("#27272A"),
                spaceAfter=6,
                splitLongWords=1,
            ),
            "bullet": ParagraphStyle(
                "ReportBullet",
                parent=base_styles["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=13.5,
                leftIndent=14,
                firstLineIndent=-9,
                textColor=colors.HexColor("#27272A"),
                spaceAfter=4,
                splitLongWords=1,
            ),
            "reference": ParagraphStyle(
                "ReportReference",
                parent=base_styles["Normal"],
                fontName="Helvetica",
                fontSize=9,
                leading=13,
                leftIndent=14,
                firstLineIndent=-14,
                textColor=colors.HexColor("#27272A"),
                spaceAfter=6,
                splitLongWords=1,
                wordWrap="CJK",
            ),
        }

    def _section_block(self, heading: str, body_flowables: list) -> list:
        """Group a section heading with its opening content to prevent orphan headings."""
        header = [
            Paragraph(_escape_text(heading), self.styles["h1"]),
            HRFlowable(
                width="100%",
                thickness=0.5,
                color=colors.HexColor("#E4E4E7"),
                spaceBefore=0,
                spaceAfter=6,
            ),
        ]
        if not body_flowables:
            return header
        return [KeepTogether([*header, body_flowables[0]]), *body_flowables[1:]]

    def _bullet(self, text: str) -> Paragraph:
        return Paragraph(f"&bull;&nbsp;{_escape_text(text)}", self.styles["bullet"])

    def build_pdf(self, state: ResearchState) -> bytes:
        """Render a complete ResearchState and its FinalReport into PDF bytes."""
        if state.final_report is None:
            raise ValueError("Cannot build PDF before final_report has been generated.")

        report = state.final_report
        plan = state.research_plan
        analysis = state.analysis

        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=LETTER,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            topMargin=0.75 * inch,
            bottomMargin=0.82 * inch,
            title=report.title,
            author="AI Research Assistant",
        )

        story: list = []

        # 1. Research Title & 2. Date of Research
        story.append(Paragraph(_escape_text(report.title), self.styles["title"]))
        research_date = state.created_at.strftime("%B %d, %Y (%H:%M UTC)")
        meta_parts = [
            f"<b>Date of Research:</b> {_escape_text(research_date)}",
            f"<b>Research ID:</b> {_escape_text(state.research_id)}",
            f"<b>Original Question:</b> {_escape_text(state.original_question)}",
        ]
        story.append(Paragraph("<br/>".join(meta_parts), self.styles["meta"]))
        story.append(
            HRFlowable(
                width="100%",
                thickness=1.0,
                color=colors.HexColor("#D4D4D8"),
                spaceBefore=0,
                spaceAfter=10,
            )
        )

        # 3. Executive Summary
        exec_summary = report.executive_summary or "No executive summary provided."
        story.extend(
            self._section_block(
                "1. Executive Summary",
                [Paragraph(_escape_text(exec_summary), self.styles["body"])],
            )
        )

        # 4. Research Objectives
        objective_items: list = []
        if plan:
            objective_items.append(
                Paragraph(
                    f"<b>Primary Goal:</b> {_escape_text(plan.research_goal)} "
                    f"(<i>Complexity: {_escape_text(plan.complexity)}</i>)",
                    self.styles["body"],
                )
            )
            for task in plan.tasks:
                deps = (
                    f" [depends on: {', '.join(task.depends_on)}]"
                    if task.depends_on
                    else ""
                )
                objective_items.append(
                    self._bullet(
                        f"{task.task_id} ({task.tool}): {task.description}{deps}"
                    )
                )
        else:
            objective_items.append(
                Paragraph(_escape_text(state.original_question), self.styles["body"])
            )
        story.extend(self._section_block("2. Research Objectives", objective_items))

        # 5. Methodology
        methodology_text = report.research_methodology or (
            f"Executed multi-agent workflow across {len(state.sources)} retrieved source(s)."
        )
        story.extend(
            self._section_block(
                "3. Methodology",
                [Paragraph(_escape_text(methodology_text), self.styles["body"])],
            )
        )

        # 6. Detailed Findings
        finding_sections = report.detailed_findings or report.sections
        finding_items: list = []
        if finding_sections:
            for sec in finding_sections:
                finding_items.append(Paragraph(_escape_text(sec.heading), self.styles["h2"]))
                finding_items.append(Paragraph(_escape_text(sec.content), self.styles["body"]))
        else:
            finding_items.append(
                Paragraph(
                    "No detailed findings sections were produced for this run.",
                    self.styles["body"],
                )
            )
        story.extend(self._section_block("4. Detailed Findings", finding_items))

        # 7. Comparisons
        comparisons = list(report.comparisons)
        if not comparisons and analysis:
            comparisons = [
                *(f"Agreement: {item}" for item in analysis.common_findings),
                *(f"Conflict: {item}" for item in analysis.conflicting_findings),
            ]
        comp_items = (
            [self._bullet(item) for item in comparisons]
            if comparisons
            else [
                Paragraph(
                    "No cross-source comparisons or conflicts were identified.",
                    self.styles["body"],
                )
            ]
        )
        story.extend(self._section_block("5. Comparisons", comp_items))

        # 8. Analysis
        analysis_items: list = []
        if analysis:
            if analysis.verified_facts:
                analysis_items.append(Paragraph("Verified Facts", self.styles["h2"]))
                for fact in analysis.verified_facts:
                    refs = (
                        f" ({', '.join(fact.source_titles)})"
                        if fact.source_titles
                        else ""
                    )
                    analysis_items.append(self._bullet(f"{fact.statement}{refs}"))
            if analysis.interpretations:
                analysis_items.append(Paragraph("Interpretations", self.styles["h2"]))
                for interp in analysis.interpretations:
                    basis = f" — Basis: {interp.basis}" if interp.basis else ""
                    analysis_items.append(
                        self._bullet(f"{interp.interpretation}{basis}")
                    )
            if analysis.conclusions:
                analysis_items.append(
                    Paragraph("Evidence-Supported Conclusions", self.styles["h2"])
                )
                for concl in analysis.conclusions:
                    analysis_items.append(self._bullet(concl.conclusion))
        if not analysis_items:
            analysis_items.append(
                Paragraph(
                    "No structured evidence analysis records were available.",
                    self.styles["body"],
                )
            )
        story.extend(self._section_block("6. Analysis", analysis_items))

        # 9. Conclusion
        conclusion_text = report.conclusion or (
            "; ".join(c.conclusion for c in analysis.conclusions)
            if analysis and analysis.conclusions
            else "See executive summary and verified references."
        )
        story.extend(
            self._section_block(
                "7. Conclusion",
                [Paragraph(_escape_text(conclusion_text), self.styles["body"])],
            )
        )

        # 10. Limitations
        limitations = list(report.limitations)
        if not limitations and analysis:
            limitations = list(analysis.missing_information or analysis.gaps_or_limitations)
        for err in state.errors:
            if err not in limitations:
                limitations.append(err)
        limitation_items = (
            [self._bullet(item) for item in limitations]
            if limitations
            else [Paragraph("No explicit limitations recorded.", self.styles["body"])]
        )
        story.extend(self._section_block("8. Limitations", limitation_items))

        # 11. References with clickable source URLs (never fabricated)
        ref_items: list = []
        if report.references:
            for ref in report.references:
                meta_bits = [
                    ref.source_type,
                    ", ".join(ref.authors[:3]) if ref.authors else None,
                    ref.published_date,
                    f"DOI: {ref.doi}" if ref.doi else None,
                ]
                meta_str = " · ".join(bit for bit in meta_bits if bit)
                line = f"<b>[{ref.index}] {_escape_text(ref.title)}</b>"
                if meta_str:
                    line += f" — {_escape_text(meta_str)}"
                if ref.url:
                    line += f"<br/>{_wrappable_url_markup(ref.url)}"
                ref_items.append(Paragraph(line, self.styles["reference"]))
        elif state.sources:
            for idx, src in enumerate(state.sources, start=1):
                line = f"<b>[{idx}] {_escape_text(src.title)}</b> ({_escape_text(src.source_type)})"
                if src.url:
                    line += f"<br/>{_wrappable_url_markup(src.url)}"
                ref_items.append(Paragraph(line, self.styles["reference"]))
        else:
            ref_items.append(
                Paragraph(
                    "No verified external sources were retrieved for this report.",
                    self.styles["body"],
                )
            )
        story.extend(self._section_block("9. References", ref_items))

        story.append(Spacer(1, 0.1 * inch))
        doc.build(story, canvasmaker=_NumberedCanvas)
        return buffer.getvalue()


def get_pdf_report_service() -> PDFReportService:
    """FastAPI dependency returning a PDFReportService instance."""
    return PDFReportService()
