import { Check, Copy, Download, ExternalLink, FileDown, FileText, Loader2 } from 'lucide-react'
import { useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { downloadResearchReportPdf } from '../services/api'

const MARKDOWN_COMPONENTS = {
  h1: ({ children }) => (
    <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50 mb-4">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="text-lg font-semibold text-zinc-900 dark:text-zinc-100 mt-6 mb-2.5 pb-1.5 border-b border-zinc-200 dark:border-zinc-800">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="text-base font-medium text-zinc-900 dark:text-zinc-100 mt-4 mb-1.5">
      {children}
    </h3>
  ),
  p: ({ children }) => (
    <p className="text-sm leading-7 text-zinc-700 dark:text-zinc-300 mb-3">{children}</p>
  ),
  ul: ({ children }) => (
    <ul className="list-disc pl-5 space-y-1.5 text-sm text-zinc-700 dark:text-zinc-300 mb-3">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="list-decimal pl-5 space-y-1.5 text-sm text-zinc-700 dark:text-zinc-300 mb-3">
      {children}
    </ol>
  ),
  li: ({ children }) => <li className="leading-6">{children}</li>,
  blockquote: ({ children }) => (
    <blockquote className="border-l-2 border-zinc-300 dark:border-zinc-700 pl-4 italic text-sm text-zinc-600 dark:text-zinc-400 my-3">
      {children}
    </blockquote>
  ),
  code: ({ children }) => (
    <code className="rounded bg-zinc-100 dark:bg-zinc-800 px-1.5 py-0.5 font-mono text-xs text-zinc-800 dark:text-zinc-200">
      {children}
    </code>
  ),
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="text-zinc-900 dark:text-zinc-100 underline decoration-zinc-400 hover:decoration-zinc-900 dark:hover:decoration-zinc-100"
    >
      {children}
    </a>
  ),
}

  export function FinalReportViewer({ report, researchId = null, loading = false }) {
    const [copied, setCopied] = useState(false)
    const [downloadingPdf, setDownloadingPdf] = useState(false)
    const [pdfError, setPdfError] = useState(null)

    if (loading && !report) {
      return (
        <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-6 space-y-3">
          <div className="h-6 w-1/2 rounded bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
          <div className="h-4 w-full rounded bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
          <div className="h-4 w-5/6 rounded bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
        </section>
      )
    }

    if (!report) {
      return (
        <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-5 py-10 text-center text-sm text-zinc-500 dark:text-zinc-400">
          The final research report will render here after evidence analysis completes.
        </section>
      )
    }

    const markdownContent = report.markdown || `# ${report.title}\n\n${report.executive_summary}`

    const handleCopy = async () => {
      try {
        await navigator.clipboard.writeText(markdownContent)
        setCopied(true)
        window.setTimeout(() => setCopied(false), 1800)
      } catch {
        // Clipboard blocked in restricted browser contexts.
      }
    }

    const handleExport = () => {
      const slug = (report.title || 'research-report')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/(^-|-$)/g, '')
      const blob = new Blob([markdownContent], { type: 'text/markdown;charset=utf-8' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `${slug || 'research-report'}.md`
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
      URL.revokeObjectURL(url)
    }

    const handleDownloadPdf = async () => {
      if (!researchId || downloadingPdf) return
      setDownloadingPdf(true)
      setPdfError(null)
      try {
        await downloadResearchReportPdf(researchId, report.title)
      } catch (err) {
        setPdfError(err instanceof Error ? err.message : 'Failed to download PDF report.')
      } finally {
        setDownloadingPdf(false)
      }
    }

    return (
      <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 dark:border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-2">
            <FileText className="h-4 w-4 text-zinc-500 dark:text-zinc-400" />
            <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              Final Report
            </h2>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-700 transition-colors cursor-pointer"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? 'Copied' : 'Copy'}
            </button>

            <button
              type="button"
              onClick={handleExport}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-700 transition-colors cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              Export .md
            </button>

            {researchId && (
              <button
                type="button"
                onClick={handleDownloadPdf}
                disabled={downloadingPdf}
                className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 dark:bg-zinc-100 px-3 py-1.5 text-xs font-medium text-white dark:text-zinc-900 hover:bg-zinc-800 dark:hover:bg-zinc-200 disabled:opacity-50 transition-colors cursor-pointer"
              >
                {downloadingPdf ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FileDown className="h-3.5 w-3.5" />
                )}
                {downloadingPdf ? 'Generating PDF...' : 'Download PDF'}
              </button>
            )}
          </div>
        </div>

        {pdfError && (
          <div
            role="alert"
            className="border-b border-rose-200 dark:border-rose-900/50 bg-rose-50 dark:bg-rose-950/30 px-5 py-2.5 text-xs text-rose-700 dark:text-rose-300"
          >
            {pdfError}
          </div>
        )}

        <div className="p-6 md:p-8">
          <Markdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
            {markdownContent}
          </Markdown>

          {report.references && report.references.length > 0 && (
            <div className="mt-8 pt-6 border-t border-zinc-200 dark:border-zinc-800 space-y-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
                Verified Source References ({report.references.length})
              </h3>
              <ol className="space-y-2">
                {report.references.map((ref) => (
                  <li
                    key={ref.index}
                    className="flex flex-wrap items-baseline justify-between gap-2 rounded-lg border border-zinc-100 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-950/40 px-3.5 py-2.5 text-xs"
                  >
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <p className="font-medium text-zinc-900 dark:text-zinc-100">
                        [{ref.index}] {ref.title}
                      </p>
                      <p className="text-zinc-500 dark:text-zinc-400">
                        {[
                          ref.source_type,
                          ref.authors?.slice(0, 3).join(', '),
                          ref.published_date,
                          ref.doi ? `DOI: ${ref.doi}` : null,
                        ]
                          .filter(Boolean)
                          .join(' · ')}
                      </p>
                    </div>
                    {ref.url && (
                      <a
                        href={ref.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 font-medium text-zinc-700 dark:text-zinc-200 hover:underline"
                      >
                        Source
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    )}
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>
      </section>
    )
  }
