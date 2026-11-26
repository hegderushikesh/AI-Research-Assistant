import { Calendar, ExternalLink, FileText, Globe, Quote } from 'lucide-react'
import { useMemo, useState } from 'react'
import { extractDomain, formatPublishedDate } from '../utils/formatters'

const SOURCE_LABELS = {
  all: 'All',
  web: 'Web',
  arxiv: 'arXiv',
  semantic_scholar: 'Semantic Scholar',
  crossref: 'Crossref',
}

export function SourceExplorer({ sources = [], loading = false }) {
  const [filterType, setFilterType] = useState('all')
  const [searchQuery, setSearchQuery] = useState('')

  const availableTypes = useMemo(() => {
    const counts = { all: sources.length }
    for (const src of sources) {
      counts[src.source_type] = (counts[src.source_type] || 0) + 1
    }
    return counts
  }, [sources])

  const filteredSources = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    return sources.filter((src) => {
      if (filterType !== 'all' && src.source_type !== filterType) return false
      if (!q) return true
      return (
        src.title?.toLowerCase().includes(q) ||
        src.url?.toLowerCase().includes(q) ||
        src.abstract?.toLowerCase().includes(q) ||
        src.snippet?.toLowerCase().includes(q)
      )
    })
  }, [sources, filterType, searchQuery])

  return (
    <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 dark:border-zinc-800 px-5 py-4">
        <div>
          <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
            Source Explorer
          </h2>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            {sources.length} verified source{sources.length === 1 ? '' : 's'} with preserved URLs
          </p>
        </div>

        <input
          type="search"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Filter sources..."
          className="rounded-lg border border-zinc-200 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-3 py-1.5 text-xs text-zinc-900 dark:text-zinc-100 placeholder:text-zinc-400 focus:outline-none"
        />
      </div>

      {sources.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 border-b border-zinc-100 dark:border-zinc-800 px-5 py-2.5 bg-zinc-50/50 dark:bg-zinc-950/30">
          {Object.entries(SOURCE_LABELS).map(([key, label]) => {
            const count = availableTypes[key] || 0
            if (key !== 'all' && count === 0) return null
            const active = filterType === key
            return (
              <button
                key={key}
                type="button"
                onClick={() => setFilterType(key)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900'
                    : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                }`}
              >
                {label} ({count})
              </button>
            )
          })}
        </div>
      )}

      {loading && sources.length === 0 ? (
        <div className="p-5 space-y-3">
          <div className="h-20 rounded-lg bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
          <div className="h-20 rounded-lg bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
        </div>
      ) : filteredSources.length === 0 ? (
        <div className="px-5 py-10 text-center text-sm text-zinc-500 dark:text-zinc-400">
          {sources.length === 0
            ? 'Sources will appear here once research tasks retrieve evidence.'
            : 'No sources match the active filter.'}
        </div>
      ) : (
        <div className="divide-y divide-zinc-100 dark:divide-zinc-800">
          {filteredSources.map((src, idx) => {
            const domain = extractDomain(src.url)
            const formattedDate = formatPublishedDate(src.published_date)
            const summary = src.abstract || src.snippet

            return (
              <article key={`${src.url || src.title}-${idx}`} className="p-5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
                    <span className="rounded bg-zinc-100 dark:bg-zinc-800 px-2 py-0.5 font-medium text-zinc-700 dark:text-zinc-300">
                      {SOURCE_LABELS[src.source_type] || src.source_type}
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Globe className="h-3 w-3" />
                      {domain}
                    </span>
                    {formattedDate && (
                      <span className="inline-flex items-center gap-1">
                        <Calendar className="h-3 w-3" />
                        {formattedDate}
                      </span>
                    )}
                    {typeof src.citation_count === 'number' && (
                      <span className="inline-flex items-center gap-1">
                        <Quote className="h-3 w-3" />
                        {src.citation_count.toLocaleString()} citations
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    {src.pdf_url && (
                      <a
                        href={src.pdf_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 rounded-md border border-zinc-200 dark:border-zinc-700 px-2 py-0.5 text-[11px] font-medium text-zinc-600 dark:text-zinc-300 hover:bg-zinc-50 dark:hover:bg-zinc-800"
                      >
                        <FileText className="h-3 w-3" />
                        PDF
                      </a>
                    )}
                    {src.url && (
                      <a
                        href={src.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:underline"
                      >
                        Open source
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    )}
                  </div>
                </div>

                <h3 className="text-sm font-medium text-zinc-900 dark:text-zinc-100">
                  {src.url ? (
                    <a
                      href={src.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:underline"
                    >
                      {src.title}
                    </a>
                  ) : (
                    src.title
                  )}
                </h3>

                {src.authors && src.authors.length > 0 && (
                  <p className="text-xs text-zinc-500 dark:text-zinc-400">
                    {src.authors.slice(0, 5).join(', ')}
                    {src.authors.length > 5 ? ' et al.' : ''}
                  </p>
                )}

                {summary && (
                  <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300 line-clamp-3">
                    {summary}
                  </p>
                )}

                {src.doi && (
                  <p className="text-[11px] font-mono text-zinc-400 dark:text-zinc-500">
                    DOI: {src.doi}
                  </p>
                )}
              </article>
            )
          })}
        </div>
      )}
    </section>
  )
}
