import { ArrowRight, BookOpen, Clock, Loader2, Search, Sparkles } from 'lucide-react'
import { useState } from 'react'
import { StatusBadge } from './StatusBadge'

const EXAMPLE_QUESTIONS = [
  'Compare recent Retrieval-Augmented Generation architectures on arXiv and evaluate citation impact.',
  "What is the DOI, publication year, and citation context of 'Attention Is All You Need'?",
  'How do local quantized Qwen3 models perform on tool calling and structured JSON extraction?',
  'Survey recent benchmarks for evaluating hallucination rates in LLM research assistants.',
]

export function ResearchInputHero({
  onSubmit,
  submitting,
  history,
  onSelectRun,
  error,
}) {
  const [question, setQuestion] = useState('')
  const [maxTasks, setMaxTasks] = useState(4)

  const handleSubmit = async (e) => {
    e.preventDefault()
    const trimmed = question.trim()
    if (!trimmed || submitting) return
    try {
      await onSubmit(trimmed, maxTasks)
    } catch {
      // Error surfaced via parent error banner.
    }
  }

  const handleKeyDown = (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      handleSubmit(e)
    }
  }

  return (
    <div className="mx-auto max-w-3xl py-10 md:py-16 space-y-10">
      <div className="space-y-3 text-center">
        <div className="inline-flex items-center gap-1.5 rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-3 py-1 text-xs font-medium text-zinc-600 dark:text-zinc-300">
          <Sparkles className="h-3.5 w-3.5" />
          Local Multi-Agent Research Workspace
        </div>
        <h1 className="text-3xl md:text-4xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">
          What do you want to research?
        </h1>
        <p className="text-sm md:text-base text-zinc-500 dark:text-zinc-400 max-w-xl mx-auto">
          Decompose complex questions into editable plans, gather grounded academic and web
          sources, and synthesize citation-backed reports.
        </p>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-rose-200 dark:border-rose-900/60 bg-rose-50 dark:bg-rose-950/40 px-4 py-3 text-sm text-rose-700 dark:text-rose-300"
        >
          {error}
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 shadow-sm focus-within:border-zinc-400 dark:focus-within:border-zinc-600 transition-colors"
      >
        <div className="p-4">
          <label htmlFor="research-question-input" className="sr-only">
            Research question
          </label>
          <textarea
            id="research-question-input"
            rows={4}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a research question, request a literature comparison, or verify a paper's DOI and citations..."
            className="w-full resize-none bg-transparent text-sm md:text-base text-zinc-900 dark:text-zinc-100 placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-100 dark:border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-3 text-xs text-zinc-500 dark:text-zinc-400">
            <label htmlFor="max-tasks-select" className="inline-flex items-center gap-2">
              <span>Max tasks:</span>
              <select
                id="max-tasks-select"
                value={maxTasks}
                onChange={(e) => setMaxTasks(Number(e.target.value))}
                className="rounded-md border border-zinc-200 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-2 py-1 text-xs font-medium text-zinc-700 dark:text-zinc-200 focus:outline-none"
              >
                <option value={2}>2</option>
                <option value={3}>3</option>
                <option value={4}>4</option>
                <option value={5}>5</option>
                <option value={6}>6</option>
              </select>
            </label>
            <span className="hidden sm:inline text-zinc-400">Ctrl + Enter to plan</span>
          </div>

          <button
            type="submit"
            disabled={submitting || question.trim().length < 3}
            className="inline-flex items-center gap-2 rounded-lg bg-zinc-900 dark:bg-zinc-100 px-4 py-2 text-sm font-medium text-white dark:text-zinc-900 hover:bg-zinc-800 dark:hover:bg-zinc-200 disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Planning...
              </>
            ) : (
              <>
                <Search className="h-4 w-4" />
                Generate Plan
                <ArrowRight className="h-3.5 w-3.5" />
              </>
            )}
          </button>
        </div>
      </form>

      <section className="space-y-3">
        <h2 className="text-xs font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
          Example Research Questions
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {EXAMPLE_QUESTIONS.map((example) => (
            <button
              key={example}
              type="button"
              onClick={() => setQuestion(example)}
              className="group text-left rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-3.5 text-xs md:text-sm text-zinc-700 dark:text-zinc-300 hover:border-zinc-300 dark:hover:border-zinc-700 hover:bg-zinc-50 dark:hover:bg-zinc-900 transition-colors cursor-pointer"
            >
              <div className="flex items-start gap-2.5">
                <BookOpen className="h-4 w-4 shrink-0 mt-0.5 text-zinc-400 group-hover:text-zinc-600 dark:group-hover:text-zinc-200" />
                <span>{example}</span>
              </div>
            </button>
          ))}
        </div>
      </section>

      {history.length > 0 && (
        <section className="space-y-3">
          <h2 className="text-xs font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Recent Research History
          </h2>
          <div className="divide-y divide-zinc-200 dark:divide-zinc-800 rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900">
            {history.slice(0, 5).map((run) => (
              <button
                key={run.research_id}
                type="button"
                onClick={() => onSelectRun(run.research_id)}
                className="w-full flex items-center justify-between gap-4 px-4 py-3 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/60 transition-colors cursor-pointer"
              >
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-zinc-900 dark:text-zinc-100">
                    {run.original_question}
                  </p>
                  <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400 inline-flex items-center gap-2">
                    <span>{run.tasks_count} tasks</span>
                    <span>·</span>
                    <span>{run.sources_count} sources</span>
                    <span>·</span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3" />
                      {new Date(run.updated_at).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </span>
                  </p>
                </div>
                <StatusBadge status={run.current_execution_status} />
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}
