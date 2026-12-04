import { useEffect, useRef, useState } from 'react'
import type { ReactNode, DragEvent, FormEvent } from 'react'

import {
  Activity,
  ArrowUpRight,
  BrainCircuit,
  Bot,
  User,
  Send,
  Copy,
  BookOpen,
  Loader2,
  SlidersHorizontal,
  ChevronDown,
  Clock3,
  FileText,
  Files,
  LayoutDashboard,
  Search,
  Sparkles,
  Upload,
  RefreshCw,
  Database,
  HardDrive,
  MessageSquare,
  Trash2,
  Target,
} from 'lucide-react'

import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import {
  getDocuments,
  uploadDocument,
  searchDocuments,
  getModelEvaluation,
  type Document,
  type SearchResult,
  type ModelComparisonResponse,
} from './services/api'

// --------------------------------------------------
// CONFIGURATION
// --------------------------------------------------

const API_BASE_URL = 'http://127.0.0.1:8000'

// --------------------------------------------------
// TYPES
// --------------------------------------------------

type DocumentItem = Document

interface Citation {
  source_id?: string
  filename?: string
  chunk_id?: string
  page_number?: number | null
  text?: string
  [key: string]: unknown
}

interface AssistantMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  model?: string
  timestamp: Date
}

// --------------------------------------------------
// SHARED HELPERS
// --------------------------------------------------

function formatSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatDate(value?: string): string {
  if (!value) return '—'

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) return '—'

  return date.toLocaleDateString('en-IN', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  })
}

function getFileColor(type: string): string {
  switch (type.toLowerCase()) {
    case 'pdf':
      return 'text-red-400'
    case 'docx':
      return 'text-blue-400'
    case 'txt':
      return 'text-emerald-400'
    default:
      return 'text-violet-400'
  }
}

function getErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error) return error.message

  if (
    typeof error === 'object' &&
    error !== null &&
    'response' in error
  ) {
    const response = error.response

    if (
      typeof response === 'object' &&
      response !== null &&
      'data' in response
    ) {
      const data = response.data

      if (
        typeof data === 'object' &&
        data !== null &&
        'detail' in data
      ) {
        return String(data.detail)
      }
    }
  }

  return fallback
}

// --------------------------------------------------
// METRIC CARD
// --------------------------------------------------

function MetricCard({
  title,
  value,
  change,
  icon,
  subtitle,
}: {
  title: string
  value: string
  change?: string
  icon: ReactNode
  subtitle: string
}) {
  return (
    <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-5 transition hover:border-violet-500/30">
      <div className="flex items-center justify-between">
        <span className="text-xs text-zinc-500">{title}</span>

        <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-500/10 text-violet-400">
          {icon}
        </div>
      </div>

      <div className="mt-5 flex items-end justify-between gap-2">
        <h3 className="text-2xl font-semibold tracking-tight">
          {value}
        </h3>

        {change && (
          <span className="mb-1 text-[10px] text-emerald-400">
            {change}
          </span>
        )}
      </div>

      <p className="mt-2 text-[10px] text-zinc-600">
        {subtitle}
      </p>
    </div>
  )
}

// --------------------------------------------------
// ENGINE STATUS
// --------------------------------------------------

function EngineStatus({
  name,
  status,
}: {
  name: string
  status: string
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-xs text-zinc-400">{name}</span>

      <span className="flex shrink-0 items-center gap-1.5 text-[10px] text-emerald-400">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
        {status}
      </span>
    </div>
  )
}

// --------------------------------------------------
// DOCUMENTS PAGE
// --------------------------------------------------

function DocumentsPage() {
  const [documents, setDocuments] = useState<Document[]>([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)

  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [search, setSearch] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
    async function handleDeleteDocument(documentId: string) {
    const confirmed = window.confirm(
      'Are you sure you want to delete this document? This will permanently remove the document and its indexed data.',
    )

    if (!confirmed) return

    try {
      setDeletingId(documentId)
      setError('')
      setSuccess('')

      const response = await fetch(
        `http://localhost:8000/api/v1/documents/${documentId}`,
        {
          method: 'DELETE',
        },
      )

      if (!response.ok) {
        throw new Error('Failed to delete document.')
      }

      setSuccess('Document deleted successfully.')
      await refreshDocuments()
    } catch {
      setError('Unable to delete document. Please try again.')
    } finally {
      setDeletingId(null)
    }
  }
  async function refreshDocuments() {
    try {
      setLoading(true)

      const data = await getDocuments()

      setDocuments(data)
      setError('')
    } catch {
      setError(
        'Unable to load documents. Please check whether the backend is running.',
      )
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refreshDocuments()
  }, [])

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0 || uploading) return

    const file = files[0]
    const extension = file.name.split('.').pop()?.toLowerCase()

    setError('')
    setSuccess('')

    if (!extension || !['pdf', 'docx', 'txt'].includes(extension)) {
      setError('Only PDF, DOCX and TXT files are supported.')
      return
    }

    if (file.size === 0) {
      setError('The selected file is empty.')
      return
    }

    if (file.size > 20 * 1024 * 1024) {
      setError('File size must not exceed 20 MB.')
      return
    }

    try {
      setUploading(true)
      setProgress(0)

      const result = await uploadDocument(file, (value) => {
        setProgress(value)
      })

      setSuccess(
        `${result.document.filename} was uploaded and indexed successfully.`,
      )

      await refreshDocuments()
    } catch (err: unknown) {
      setError(
        getErrorMessage(
          err,
          'Document upload failed. Please try again.',
        ),
      )
    } finally {
      setUploading(false)
      setProgress(0)

      if (fileInput.current) {
        fileInput.current.value = ''
      }
    }
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragging(false)
    void handleFiles(event.dataTransfer.files)
  }

  const filteredDocuments = documents.filter((doc) =>
    doc.filename.toLowerCase().includes(search.toLowerCase()),
  )

  const totalChunks = documents.reduce(
    (sum, doc) => sum + (doc.chunk_count || 0),
    0,
  )

  const totalSize = documents.reduce(
    (sum, doc) => sum + (doc.size_bytes || 0),
    0,
  )

  return (
    <div className="space-y-7">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-xs text-violet-400">
            <Sparkles size={14} />
            DOCUMENT INTELLIGENCE
          </div>

          <h1 className="text-3xl font-semibold tracking-tight">
            Documents
          </h1>

          <p className="mt-2 text-sm text-zinc-500">
            Upload, organize and index your knowledge base.
          </p>
        </div>

        <button
          onClick={() => void refreshDocuments()}
          disabled={loading}
          className="flex items-center gap-2 rounded-xl border border-white/10 px-4 py-3 text-sm text-zinc-300 transition hover:bg-white/5 disabled:opacity-50"
        >
          <RefreshCw
            size={15}
            className={loading ? 'animate-spin' : ''}
          />
          Refresh Library
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <MetricCard
          title="Total Documents"
          value={loading ? '...' : documents.length.toLocaleString()}
          icon={<Files size={19} />}
          subtitle="Uploaded documents"
        />

        <MetricCard
          title="Total Chunks"
          value={loading ? '...' : totalChunks.toLocaleString()}
          icon={<Database size={19} />}
          subtitle="Indexed text segments"
        />

        <MetricCard
          title="Storage Used"
          value={loading ? '...' : formatSize(totalSize)}
          icon={<HardDrive size={19} />}
          subtitle="Uploaded file storage"
        />
      </div>

      <div
        onDragOver={(event) => {
          event.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node)) {
            setIsDragging(false)
          }
        }}
        onDrop={handleDrop}
        onClick={() => {
          if (!uploading) fileInput.current?.click()
        }}
        className={`cursor-pointer rounded-2xl border border-dashed p-10 text-center transition ${
          isDragging
            ? 'border-violet-400 bg-violet-500/10'
            : 'border-violet-500/40 bg-gradient-to-br from-violet-500/[0.08] to-blue-500/[0.04] hover:border-violet-400'
        } ${uploading ? 'cursor-not-allowed opacity-80' : ''}`}
      >
        <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-violet-500/15 text-violet-300">
          <Upload size={25} />
        </div>

        <h3 className="mt-5 text-lg font-semibold">
          {uploading ? 'Uploading your document...' : 'Upload your documents'}
        </h3>

        <p className="mt-2 text-sm text-zinc-500">
          Drag and drop your files here or click to browse.
        </p>

        <p className="mt-3 text-xs text-zinc-600">
          PDF · DOCX · TXT · Maximum 20 MB
        </p>

        {uploading && (
          <div className="mx-auto mt-6 max-w-md">
            <div className="h-2 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-gradient-to-r from-violet-500 to-blue-500 transition-all duration-200"
                style={{ width: `${progress}%` }}
              />
            </div>

            <p className="mt-2 text-xs text-violet-300">
              Transfer progress: {progress}%
            </p>
          </div>
        )}

        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.docx,.txt"
          className="hidden"
          disabled={uploading}
          onChange={(event) => {
            void handleFiles(event.target.files)
          }}
        />
      </div>

      {error && (
        <div className="rounded-xl border border-red-500/20 bg-red-500/10 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {success && (
        <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/10 p-4 text-sm text-emerald-300">
          {success}
        </div>
      )}

      <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="font-semibold">Document Library</h3>
            <p className="mt-1 text-xs text-zinc-500">
              Your indexed knowledge base
            </p>
          </div>

          <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3">
            <Search size={15} className="text-zinc-500" />

            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search documents..."
              className="w-48 bg-transparent py-2.5 text-sm text-zinc-200 outline-none placeholder:text-zinc-600"
            />
          </div>
        </div>

        <div className="mt-6 overflow-x-auto">
          <table className="w-full min-w-[680px] text-left">
            <thead>
              <tr className="border-b border-white/[0.07] text-[10px] uppercase tracking-wider text-zinc-600">
                <th className="pb-4 font-medium">Document</th>
                <th className="pb-4 font-medium">Size</th>
                <th className="pb-4 font-medium">Chunks</th>
                <th className="pb-4 font-medium">Uploaded</th>
                <th className="pb-4 font-medium">Status</th>
                <th className="px-4 font-medium">Action</th>
              </tr>
            </thead>

            <tbody>
              {loading ? (
                <tr>
                  <td colSpan={5} className="py-12 text-center text-sm text-zinc-500">
                    Loading your document library...
                  </td>
                </tr>
              ) : filteredDocuments.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-12 text-center">
                    <Files size={30} className="mx-auto text-zinc-700" />

                    <p className="mt-3 text-sm text-zinc-400">
                      {search
                        ? 'No matching documents found.'
                        : 'No documents uploaded yet.'}
                    </p>

                    <p className="mt-1 text-xs text-zinc-600">
                      Upload a document to start building your knowledge base.
                    </p>
                  </td>
                </tr>
              ) : (
                filteredDocuments.map((doc) => (
                  <tr
                    key={doc.document_id}
                    className="border-b border-white/[0.05] transition hover:bg-white/[0.02] last:border-0"
                  >
                    <td className="py-4">
                      <div className="flex items-center gap-3">
                        <div
                          className={`flex h-10 w-10 items-center justify-center rounded-xl bg-white/[0.04] ${getFileColor(doc.file_type)}`}
                        >
                          <FileText size={19} />
                        </div>

                        <div>
                          <p className="text-sm font-medium text-zinc-200">
                            {doc.filename}
                          </p>

                          <p className="mt-1 text-[10px] uppercase text-zinc-600">
                            {doc.file_type}
                          </p>
                        </div>
                      </div>
                    </td>

                    <td className="py-4 text-xs text-zinc-400">
                      {formatSize(doc.size_bytes)}
                    </td>

                    <td className="py-4 text-xs text-zinc-400">
                      {doc.chunk_count}
                    </td>

                    <td className="py-4 text-xs text-zinc-500">
                      {formatDate(doc.uploaded_at)}
                    </td>

                    <td className="py-4">
  <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-[10px] text-emerald-400">
    {doc.status}
  </span>
</td>

<td className="py-4">
  <button
    onClick={() => handleDeleteDocument(doc.document_id)}
    disabled={deletingId === doc.document_id}
    className="rounded-lg border border-red-500/20 bg-red-500/10 px-3 py-1.5 text-xs text-red-400 transition hover:bg-red-500/20 disabled:opacity-50"
  >
    {deletingId === doc.document_id ? 'Deleting...' : 'Delete'}
  </button>
</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="mt-5 flex items-center justify-between border-t border-white/[0.06] pt-4 text-xs text-zinc-600">
          <span>
            Showing {filteredDocuments.length} of {documents.length} documents
          </span>

          <span>SemanticAI Document Intelligence</span>
        </div>
      </div>
    </div>
  )
}

// --------------------------------------------------
// SEARCH SCORE CARD
// --------------------------------------------------

function SearchScore({
  label,
  value,
  highlight = false,
}: {
  label: string
  value: string
  highlight?: boolean
}) {
  return (
    <div
      className={`rounded-xl border p-3 ${
        highlight
          ? 'border-violet-500/20 bg-violet-500/[0.06]'
          : 'border-white/[0.06] bg-white/[0.02]'
      }`}
    >
      <p className="text-[10px] text-zinc-500">{label}</p>

      <p
        className={`mt-2 text-sm font-semibold tabular-nums ${
          highlight ? 'text-violet-300' : 'text-zinc-300'
        }`}
      >
        {value}
      </p>
    </div>
  )
}

// --------------------------------------------------
// SEMANTIC SEARCH PAGE
// --------------------------------------------------

function SemanticSearchPage() {
  const [query, setQuery] = useState('')
  const [topK, setTopK] = useState(5)
  const [results, setResults] = useState<SearchResult[]>([])
  const [loading, setLoading] = useState(false)
  const [searched, setSearched] = useState(false)
  const [error, setError] = useState('')
  const [expandedChunks, setExpandedChunks] = useState<string[]>([])

  async function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const trimmedQuery = query.trim()

    if (!trimmedQuery) {
      setError('Enter a question or search phrase first.')
      setResults([])
      setSearched(false)
      return
    }

    try {
      setLoading(true)
      setError('')
      setSearched(false)
      setExpandedChunks([])

      const response = await searchDocuments(trimmedQuery, topK)

      setResults(response.results ?? [])
      setSearched(true)
    } catch (err: unknown) {
      setError(
        getErrorMessage(
          err,
          'Search failed. Check that the SemanticAI backend is running.',
        ),
      )

      setResults([])
      setSearched(false)
    } finally {
      setLoading(false)
    }
  }

  function toggleChunk(chunkId: string) {
    setExpandedChunks((current) =>
      current.includes(chunkId)
        ? current.filter((id) => id !== chunkId)
        : [...current, chunkId],
    )
  }

  function formatScore(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? value.toFixed(4)
      : '—'
  }

  return (
    <div className="space-y-7">
      <section>
        <div className="mb-2 flex items-center gap-2 text-xs text-violet-400">
          <Sparkles size={14} />
          INTELLIGENT INFORMATION RETRIEVAL
        </div>

        <h1 className="text-3xl font-semibold tracking-tight">
          Semantic Search
        </h1>

        <p className="mt-2 text-sm text-zinc-500">
          Search the meaning of your documents, not just matching keywords.
        </p>
      </section>

      <section className="rounded-2xl border border-violet-500/20 bg-gradient-to-br from-violet-500/[0.08] to-blue-500/[0.04] p-5 sm:p-6">
        <div className="mb-4 flex items-center gap-2">
          <Search size={18} className="text-violet-400" />
          <h2 className="font-semibold">Search your knowledge base</h2>
        </div>

        <form onSubmit={(event) => void handleSearch(event)}>
          <div className="flex flex-col gap-3 md:flex-row">
            <div className="flex min-w-0 flex-1 items-center gap-3 rounded-xl border border-white/10 bg-[#0d0d15] px-4 py-3 focus-within:border-violet-500/50">
              <Search size={18} className="shrink-0 text-zinc-500" />

              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Ask a question or search for a concept..."
                className="w-full bg-transparent text-sm text-zinc-200 outline-none placeholder:text-zinc-600"
                maxLength={2000}
                aria-label="Semantic search query"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-blue-600 px-6 py-3 text-sm font-medium transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 size={17} className="animate-spin" />
                  Searching...
                </>
              ) : (
                <>
                  <Search size={17} />
                  Search
                </>
              )}
            </button>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs text-zinc-500">
              <SlidersHorizontal size={14} />
              Results to retrieve
            </div>

            <select
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
              className="rounded-lg border border-white/10 bg-[#11111a] px-3 py-2 text-xs text-zinc-300 outline-none focus:border-violet-500"
              aria-label="Number of search results"
            >
              <option value={3}>Top 3 results</option>
              <option value={5}>Top 5 results</option>
              <option value={10}>Top 10 results</option>
              <option value={20}>Top 20 results</option>
            </select>
          </div>
        </form>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/20 bg-red-500/10 p-4 text-sm text-red-300"
        >
          {error}
        </div>
      )}

      {loading && (
        <div className="flex items-center gap-3 rounded-xl border border-white/[0.07] bg-[#11111a] p-5 text-sm text-zinc-400">
          <Loader2 size={18} className="animate-spin text-violet-400" />
          Searching your indexed documents...
        </div>
      )}

      {searched && !loading && (
        <section className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-semibold">Search Results</h2>

              <p className="mt-1 text-xs text-zinc-500">
                {results.length} passage{results.length === 1 ? '' : 's'} retrieved
                for “{query.trim()}”
              </p>
            </div>

            <span className="rounded-full border border-violet-500/20 bg-violet-500/10 px-3 py-1.5 text-xs text-violet-300">
              Hybrid Retrieval
            </span>
          </div>

          {results.length === 0 ? (
            <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-12 text-center">
              <Search size={30} className="mx-auto text-zinc-600" />
              <h3 className="mt-4 font-medium">
                No matching passages found
              </h3>
              <p className="mt-2 text-sm text-zinc-500">
                Try a different phrase or upload more documents.
              </p>
            </div>
          ) : (
            results.map((result) => {
              const isExpanded = expandedChunks.includes(result.chunk_id)

              return (
                <article
                  key={result.chunk_id}
                  className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-5 transition hover:border-violet-500/25"
                >
                  <div className="flex items-center gap-3">
  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-violet-500/10 text-sm font-semibold text-violet-300">
    {result.rank}
  </div>

  <div className="min-w-0">
    <h3 className="truncate text-sm font-semibold text-zinc-200">
      {result.filename}
    </h3>
  </div>
</div>

                 <div className="mt-3 flex items-center gap-2 text-xs text-zinc-500">
  <FileText size={14} />
  <span>
    {result.page_number != null
      ? `Page ${result.page_number}`
      : 'Page unavailable'}
  </span>
</div>

                  <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <SearchScore
                      label="Reranker Score"
                      value={formatScore(result.reranker_score)}
                      highlight
                    />

                    <SearchScore
                      label="Semantic Score"
                      value={formatScore(result.semantic_score)}
                    />

                    <SearchScore
                      label="BM25 Score"
                      value={formatScore(result.bm25_score)}
                    />
                  </div>
                     <div className="mt-3 rounded-xl border border-white/[0.05] bg-black/20 p-4">                    <p className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      Relevant content
                    </p>

                    <p
                      className={`whitespace-pre-wrap text-sm leading-7 text-zinc-400 ${
                        isExpanded ? '' : 'line-clamp-4'
                      }`}
                    >
                      {result.text}
                    </p>

                    <button
                      type="button"
                      onClick={() => toggleChunk(result.chunk_id)}
                      className={`whitespace-pre-wrap text-[14px] leading-7 text-zinc-300 ${
                          isExpanded ? '' : 'line-clamp-5'
                        }`}

                    >
                      <ChevronDown
                        size={14}
                        className={`transition-transform ${
                          isExpanded ? 'rotate-180' : ''
                        }`}
                      />
                    </button>
                  </div>
                </article>
              )
            })
          )}
        </section>
      )}

      {!searched && !loading && !error && (
        <section className="rounded-2xl border border-white/[0.07] bg-[#11111a] px-6 py-16 text-center">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-300">
            <BrainCircuit size={27} />
          </div>

          <h3 className="mt-5 text-lg font-semibold">
            Search beyond keywords
          </h3>

          <p className="mx-auto mt-2 max-w-md text-sm leading-6 text-zinc-500">
            SemanticAI combines semantic similarity and keyword retrieval to
            find relevant passages in your uploaded documents.
          </p>
        </section>
      )}
    </div>
  )
}

// AI RESEARCH ASSISTANT
// --------------------------------------------------

function AIAssistantPage() {
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<AssistantMessage[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [topK, setTopK] = useState(3)

  const messagesEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: 'smooth',
    })
  }, [messages, loading])

  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const trimmedQuestion = question.trim()

    if (!trimmedQuestion || loading) return

    const userMessage: AssistantMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: trimmedQuestion,
      timestamp: new Date(),
    }

    setMessages((current) => [...current, userMessage])
    setQuestion('')
    setError('')
    setLoading(true)

    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: trimmedQuestion,
          top_k: topK,
        }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : `Request failed with status ${response.status}`,
        )
      }

      const assistantMessage: AssistantMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: data.answer ?? 'The API returned an empty answer.',
        citations: Array.isArray(data.citations)
          ? data.citations
          : [],
        model: data.model,
        timestamp: new Date(),
      }

      setMessages((current) => [...current, assistantMessage])
    } catch (err: unknown) {
      setError(
        getErrorMessage(
          err,
          'Unable to generate an answer. Check FastAPI and Ollama.',
        ),
      )
    } finally {
      setLoading(false)
    }
  }

  async function copyAnswer(content: string) {
    try {
      await navigator.clipboard.writeText(content)
    } catch {
      setError('Copy failed. Please select and copy the answer manually.')
    }
  }

  function clearConversation() {
    if (loading) return
    setMessages([])
    setError('')
  }

  return (
    <div className="flex min-h-[650px] h-[calc(100vh-145px)] flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-xs text-violet-400">
            <Sparkles size={14} />
            RETRIEVAL AUGMENTED GENERATION
          </div>

          <h1 className="text-3xl font-semibold tracking-tight">
            AI Research Assistant
          </h1>

          <p className="mt-2 text-sm text-zinc-500">
            Ask questions and get answers grounded in your uploaded documents.
          </p>
        </div>

        <button
          type="button"
          onClick={clearConversation}
          disabled={loading || messages.length === 0}
          className="flex items-center gap-2 rounded-xl border border-white/10 px-4 py-2.5 text-xs text-zinc-400 transition hover:bg-white/5 disabled:opacity-40"
        >
          <Trash2 size={14} />
          Clear conversation
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-violet-500/20 bg-violet-500/[0.06] px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-violet-500/15 text-violet-300">
            <BrainCircuit size={19} />
          </div>

          <div>
            <p className="text-xs font-semibold text-zinc-200">
              SemanticAI RAG Engine
            </p>

            <p className="mt-1 text-[10px] text-zinc-500">
              Hybrid Retrieval · Cross-Encoder · Local LLM
            </p>
          </div>
        </div>

        <span className="flex items-center gap-2 rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1.5 text-[10px] text-emerald-400">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
          Local AI
        </span>
      </div>

      <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border border-white/[0.07] bg-[#11111a]">
        <div className="flex items-center justify-between border-b border-white/[0.07] px-5 py-4">
          <div className="flex items-center gap-2">
            <MessageSquare size={16} className="text-violet-400" />
            <span className="text-sm font-medium">
              Research Conversation
            </span>
          </div>

          <span className="flex items-center gap-2 text-[10px] text-zinc-500">
            <Clock3 size={13} />
            {messages.length} messages
          </span>
        </div>

        <div className="min-h-0 flex-1 space-y-6 overflow-y-auto p-5">
          {messages.length === 0 && (
            <div className="flex min-h-full flex-col items-center justify-center py-10 text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-300">
                <Bot size={31} />
              </div>

              <h2 className="mt-5 text-xl font-semibold">
                Your AI research companion
              </h2>

              <p className="mt-2 max-w-md text-sm leading-6 text-zinc-500">
                Ask questions about your uploaded documents. SemanticAI retrieves
                relevant passages and generates evidence-based answers.
              </p>

              <div className="mt-7 grid w-full max-w-xl grid-cols-1 gap-3 sm:grid-cols-2">
                {[
                  'Explain the main concepts in my uploaded documents.',
                  'Summarize the most important findings.',
                  'Compare the key topics covered in my PDFs.',
                  'What evidence supports the main conclusion?',
                ].map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    onClick={() => setQuestion(suggestion)}
                    className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 text-left text-xs leading-5 text-zinc-400 transition hover:border-violet-500/30 hover:bg-violet-500/[0.05] hover:text-zinc-200"
                  >
                    {suggestion}
                    <ArrowUpRight size={13} className="mt-2 text-violet-400" />
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <div
              key={message.id}
              className={`flex gap-3 ${
                message.role === 'user' ? 'flex-row-reverse' : 'flex-row'
              }`}
            >
              <div
                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${
                  message.role === 'user'
                    ? 'bg-blue-500/15 text-blue-300'
                    : 'bg-violet-500/15 text-violet-300'
                }`}
              >
                {message.role === 'user' ? (
                  <User size={18} />
                ) : (
                  <BrainCircuit size={18} />
                )}
              </div>

              <div
                className={`min-w-0 max-w-[85%] ${
                  message.role === 'user' ? 'text-right' : ''
                }`}
              >
                <div
                  className={`mb-2 flex items-center gap-2 ${
                    message.role === 'user' ? 'justify-end' : ''
                  }`}
                >
                  <span className="text-xs font-semibold text-zinc-300">
                    {message.role === 'user' ? 'You' : 'SemanticAI'}
                  </span>

                  <span className="text-[10px] text-zinc-600">
                    {message.timestamp.toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </span>
                </div>

                <div
                  className={`rounded-2xl p-4 text-left text-sm leading-7 ${
                    message.role === 'user'
                      ? 'bg-violet-600/20 text-zinc-200'
                      : 'border border-white/[0.06] bg-white/[0.025] text-zinc-300'
                  }`}
                >
                  <p className="whitespace-pre-wrap break-words">
                    {message.content}
                  </p>

                  {message.role === 'assistant' && (
                    <button
                      type="button"
                      onClick={() => void copyAnswer(message.content)}
                      className="mt-3 flex items-center gap-1.5 text-[10px] text-zinc-500 transition hover:text-violet-300"
                    >
                      <Copy size={12} />
                      Copy answer
                    </button>
                  )}
                </div>

                {message.role === 'assistant' &&
                  message.citations &&
                  message.citations.length > 0 && (
                    <div className="mt-4 rounded-xl border border-violet-500/15 bg-violet-500/[0.04] p-4 text-left">
                      <div className="mb-3 flex items-center gap-2">
                        <BookOpen size={15} className="text-violet-400" />

                        <h4 className="text-xs font-semibold text-zinc-200">
                          Sources and citations
                        </h4>
                      </div>

                      <div className="space-y-3">
                        {message.citations.map((citation, index) => (
                          <div
                            key={`${citation.source_id ?? 'source'}-${citation.chunk_id ?? index}-${index}`}
                            className="rounded-lg border border-white/[0.06] bg-black/20 p-3"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="text-xs font-medium text-violet-300">
                                {citation.source_id ?? `Source ${index + 1}`}
                              </span>

                              <span className="text-[10px] text-zinc-500">
                                {citation.page_number != null
                                  ? `Page ${citation.page_number}`
                                  : 'Page unavailable'}
                              </span>
                            </div>

                            <p className="mt-2 text-xs text-zinc-300">
                              {citation.filename ?? 'Uploaded document'}
                            </p>

                            {citation.chunk_id && (
                              <p className="mt-1 text-[10px] text-zinc-600">
                                Chunk: {citation.chunk_id}
                              </p>
                            )}

                            {citation.text && (
                              <p className="mt-3 border-t border-white/[0.06] pt-3 text-xs leading-6 text-zinc-500">
                                {citation.text}
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                {message.role === 'assistant' && message.model && (
                  <p className="mt-2 text-[10px] text-zinc-600">
                    Generated by {message.model}
                  </p>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300">
                <BrainCircuit size={18} />
              </div>

              <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-4 py-3">
                <div className="flex items-center gap-2 text-xs text-zinc-400">
                  <Loader2 size={14} className="animate-spin text-violet-400" />
                  Searching documents and generating your answer...
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {error && (
          <div
            role="alert"
            className="mx-5 mb-3 rounded-xl border border-red-500/20 bg-red-500/10 p-3 text-xs text-red-300"
          >
            {error}
          </div>
        )}

        <div className="border-t border-white/[0.07] bg-[#0d0d15] p-4">
          <form onSubmit={(event) => void handleAsk(event)}>
            <div className="flex items-end gap-3 rounded-xl border border-white/10 bg-[#11111a] p-3 transition focus-within:border-violet-500/40">
              <textarea
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (
                    event.key === 'Enter' &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault()
                    event.currentTarget.form?.requestSubmit()
                  }
                }}
                placeholder="Ask anything about your documents..."
                rows={2}
                maxLength={2000}
                disabled={loading}
                className="max-h-32 min-h-[48px] flex-1 resize-y bg-transparent px-2 py-2 text-sm text-zinc-200 outline-none placeholder:text-zinc-600 disabled:opacity-50"
              />

              <button
                type="submit"
                disabled={loading || !question.trim()}
                className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-gradient-to-r from-violet-600 to-blue-600 text-white transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
                aria-label="Send question"
              >
                {loading ? (
                  <Loader2 size={18} className="animate-spin" />
                ) : (
                  <Send size={18} />
                )}
              </button>
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <p className="text-[10px] text-zinc-600">
                Enter to send · Shift + Enter for a new line
              </p>

              <div className="flex items-center gap-2">
                <span className="text-[10px] text-zinc-500">
                  Context passages
                </span>

                <select
                  value={topK}
                  onChange={(event) => setTopK(Number(event.target.value))}
                  disabled={loading}
                  className="rounded-lg border border-white/10 bg-[#11111a] px-2 py-1.5 text-[10px] text-zinc-400 outline-none"
                >
                  <option value={3}>3</option>
                  <option value={5}>5</option>
                  <option value={10}>10</option>
                </select>
              </div>
            </div>
          </form>

          <p className="mt-3 text-center text-[10px] text-zinc-600">
            AI-generated answers may contain errors. Verify important information
            against the cited sources.
          </p>
        </div>
      </div>
    </div>
  )
}


// --------------------------------------------------

// MODEL EVALUATION PAGE
// --------------------------------------------------

function ModelEvaluationPage() {
  const [report, setReport] = useState<ModelComparisonResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')

  async function loadEvaluation(showRefreshState = false) {
    try {
      if (showRefreshState) {
        setRefreshing(true)
      } else {
        setLoading(true)
      }

      const data = await getModelEvaluation()
      setReport(data)
      setError('')
    } catch (err: unknown) {
      setError(
        getErrorMessage(
          err,
          'Unable to load evaluation results. Check the backend and evaluation report.',
        ),
      )
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }

  useEffect(() => {
    void loadEvaluation()
  }, [])

const hybrid = report?.systems.hybrid_reranked
const reranked = report?.systems.multi_query_reranked

  const metricRows = report && hybrid && reranked
    ? [
        {
          metric: 'Precision@5',
          hybrid: hybrid.average_metrics.precision_at_k,
          reranked: reranked.average_metrics.precision_at_k,
        },
        {
          metric: 'Recall@5',
          hybrid: hybrid.average_metrics.recall_at_k,
          reranked: reranked.average_metrics.recall_at_k,
        },
        {
          metric: 'MRR',
          hybrid: hybrid.average_metrics.mrr,
          reranked: reranked.average_metrics.mrr,
        },
        {
          metric: 'NDCG@5',
          hybrid: hybrid.average_metrics.ndcg_at_k,
          reranked: reranked.average_metrics.ndcg_at_k,
        },
      ]
    : []

  const queryRows = report && hybrid && reranked
    ? hybrid.query_results.map((item) => {
        const rerankedItem = reranked.query_results.find(
          (candidate) => candidate.query_id === item.query_id,
        )

        return {
          ...item,
          rerankedMetrics: rerankedItem?.metrics,
          rerankedLatency: rerankedItem?.total_latency_ms,
        }
      })
    : []

  function formatMetric(value: number | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? value.toFixed(4)
      : '—'
  }

  function formatLatency(value: number | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? `${value.toFixed(2)} ms`
      : '—'
  }

  if (loading) {
    return (
      <div className="flex min-h-[55vh] items-center justify-center rounded-2xl border border-white/[0.07] bg-[#11111a]">
        <div className="text-center">
          <Loader2 size={28} className="mx-auto animate-spin text-violet-400" />
          <p className="mt-4 text-sm text-zinc-400">
            Loading model evaluation report...
          </p>
        </div>
      </div>
    )
  }

  if (!report || !hybrid || !reranked) {
    return (
      <div className="space-y-6">
        <section>
          <div className="mb-2 flex items-center gap-2 text-xs text-violet-400">
            <Activity size={14} />
            RETRIEVAL PERFORMANCE ANALYTICS
          </div>
          <h1 className="text-3xl font-semibold tracking-tight">
            Model Evaluation
          </h1>
          <p className="mt-2 text-sm text-zinc-500">
            Compare hybrid retrieval with cross-encoder reranking.
          </p>
        </section>

        <div className="rounded-2xl border border-red-500/20 bg-red-500/[0.06] p-6">
          <p className="font-medium text-red-300">
            Evaluation report unavailable
          </p>
          <p className="mt-2 text-sm text-zinc-400">
            {error || 'The API did not return a complete evaluation report.'}
          </p>
          <button
            type="button"
            onClick={() => void loadEvaluation(true)}
            disabled={refreshing}
            className="mt-5 flex items-center gap-2 rounded-xl border border-white/10 px-4 py-2.5 text-sm text-zinc-200 transition hover:bg-white/5 disabled:opacity-50"
          >
            <RefreshCw size={15} className={refreshing ? 'animate-spin' : ''} />
            Retry
          </button>
        </div>
      </div>
    )
  }



  return (
    <div className="space-y-7">
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-xs text-violet-400">
            <Activity size={14} />
            RETRIEVAL PERFORMANCE ANALYTICS
          </div>
          <h1 className="text-3xl font-semibold tracking-tight">
            Model Evaluation
          </h1>
          <p className="mt-2 text-sm text-zinc-500">
            Experimental comparison of hybrid retrieval and cross-encoder reranking.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadEvaluation(true)}
          disabled={refreshing}
          className="flex items-center gap-2 rounded-xl border border-white/10 px-4 py-3 text-sm text-zinc-300 transition hover:bg-white/5 disabled:opacity-50"
        >
          <RefreshCw size={15} className={refreshing ? 'animate-spin' : ''} />
          Refresh report
        </button>
      </section>

      {error && (
        <div className="rounded-xl border border-amber-500/20 bg-amber-500/[0.06] p-3 text-xs text-amber-300">
          Refresh warning: {error}. Showing the last successfully loaded report.
        </div>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          title="Precision@5"
          value={formatMetric(reranked.average_metrics.precision_at_k)}
          change="Reranked"
          icon={<Target size={19} />}
          subtitle={`Hybrid: ${formatMetric(hybrid.average_metrics.precision_at_k)}`}
        />
        <MetricCard
          title="Recall@5"
          value={formatMetric(reranked.average_metrics.recall_at_k)}
          change="Reranked"
          icon={<Search size={19} />}
          subtitle={`Hybrid: ${formatMetric(hybrid.average_metrics.recall_at_k)}`}
        />
        <MetricCard
          title="MRR"
          value={formatMetric(reranked.average_metrics.mrr)}
          change="Reranked"
          icon={<ArrowUpRight size={19} />}
          subtitle={`Hybrid: ${formatMetric(hybrid.average_metrics.mrr)}`}
        />
        <MetricCard
          title="NDCG@5"
          value={formatMetric(reranked.average_metrics.ndcg_at_k)}
          change="Reranked"
          icon={<Activity size={19} />}
          subtitle={`Hybrid: ${formatMetric(hybrid.average_metrics.ndcg_at_k)}`}
        />
      </section>

      <section className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6 xl:col-span-2">
          <div>
            <h2 className="font-semibold">Retrieval quality comparison</h2>
            <p className="mt-1 text-xs text-zinc-500">
              Average metrics across {report.total_queries} evaluation queries
            </p>
          </div>

          <div className="mt-6 h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metricRows} barGap={8}>
                <CartesianGrid stroke="#272733" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="metric"
                  stroke="#71717a"
                  tickLine={false}
                  axisLine={false}
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  domain={[0, 1]}
                  stroke="#71717a"
                  tickLine={false}
                  axisLine={false}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value) => Number(value).toFixed(4)}
                  contentStyle={{
                    background: '#181824',
                    border: '1px solid #333344',
                    borderRadius: '12px',
                    color: '#fff',
                  }}
                />
                <Legend />
                <Bar dataKey="hybrid" name="Hybrid Search" fill="#6366f1" radius={[5, 5, 0, 0]} />
                <Bar dataKey="reranked" name="Hybrid + Reranking" fill="#a78bfa" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6">
          <h2 className="font-semibold">Pipeline latency</h2>
          <p className="mt-1 text-xs text-zinc-500">
            Average measured time per query
          </p>

          <div className="mt-6 space-y-5">
            <div>
              <div className="mb-2 flex justify-between gap-3 text-xs">
                <span className="text-zinc-400">Hybrid Search</span>
                <span className="tabular-nums text-zinc-200">
                  {formatLatency(hybrid.average_total_latency_ms)}
                </span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                <div className="h-full rounded-full bg-indigo-500" style={{ width: `${Math.min(100, (hybrid.average_total_latency_ms / Math.max(reranked.average_total_latency_ms, 1)) * 100)}%` }} />
              </div>
            </div>

            <div>
              <div className="mb-2 flex justify-between gap-3 text-xs">
                <span className="text-zinc-400">Hybrid + Reranking</span>
                <span className="tabular-nums text-zinc-200">
                  {formatLatency(reranked.average_total_latency_ms)}
                </span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                <div className="h-full w-full rounded-full bg-violet-400" />
              </div>
            </div>

            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
              <p className="text-xs text-zinc-500">Average reranking overhead</p>
              <p className="mt-2 text-xl font-semibold tabular-nums text-violet-300">
                {formatLatency(reranked.average_reranking_latency_ms)}
              </p>
            </div>
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6">
          <h2 className="font-semibold">Evaluation configuration</h2>
          <p className="mt-1 text-xs text-zinc-500">
            Dataset and retrieval settings used for this report
          </p>

          <div className="mt-5 space-y-4">
            {[
              ['Evaluation dataset', report.dataset || 'Not specified'],
              ['Evaluation queries', String(report.total_queries)],
              ['Candidate pool', String(report.candidate_k)],
              ['Evaluation cutoff', `Top ${report.top_k}`],
              ['Comparison', 'Hybrid vs. Hybrid + Cross-Encoder'],
            ].map(([label, value]) => (
              <div key={label} className="flex flex-wrap justify-between gap-3 border-b border-white/[0.05] pb-3 last:border-0">
                <span className="text-xs text-zinc-500">{label}</span>
                <span className="text-right text-xs text-zinc-200">{value}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6">
          <h2 className="font-semibold">Metric interpretation</h2>
          <p className="mt-1 text-xs text-zinc-500">
            What each retrieval metric measures
          </p>

          <div className="mt-5 space-y-4">
            {[
              ['Precision@5', 'Fraction of the top five retrieved chunks that are relevant.'],
              ['Recall@5', 'Fraction of all labelled relevant chunks found in the top five.'],
              ['MRR', 'How highly the first relevant result is ranked.'],
              ['NDCG@5', 'Ranking quality with greater weight for relevant results near the top.'],
            ].map(([label, description]) => (
              <div key={label}>
                <p className="text-xs font-medium text-violet-300">{label}</p>
                <p className="mt-1 text-xs leading-5 text-zinc-500">{description}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-semibold">Query-level evaluation</h2>
            <p className="mt-1 text-xs text-zinc-500">
              Per-query results from both retrieval configurations
            </p>
          </div>
          <span className="rounded-full border border-violet-500/20 bg-violet-500/10 px-3 py-1.5 text-[10px] text-violet-300">
            {queryRows.length} queries
          </span>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[900px] text-left">
            <thead>
              <tr className="border-b border-white/[0.07] text-[10px] uppercase tracking-wider text-zinc-600">
                <th className="pb-3 pr-4 font-medium">Query</th>
                <th className="pb-3 px-3 font-medium">Hybrid P@5</th>
                <th className="pb-3 px-3 font-medium">Reranked P@5</th>
                <th className="pb-3 px-3 font-medium">Hybrid NDCG</th>
                <th className="pb-3 px-3 font-medium">Reranked NDCG</th>
                <th className="pb-3 px-3 font-medium">Hybrid latency</th>
                <th className="pb-3 pl-3 font-medium">Total latency</th>
              </tr>
            </thead>
            <tbody>
              {queryRows.map((item) => (
                <tr key={item.query_id} className="border-b border-white/[0.05] last:border-0">
                  <td className="max-w-[280px] py-4 pr-4">
                    <p className="text-[10px] text-violet-400">{item.query_id}</p>
                    <p className="mt-1 text-xs leading-5 text-zinc-300">{item.query}</p>
                  </td>
                  <td className="px-3 py-4 text-xs tabular-nums text-zinc-400">
                    {formatMetric(item.metrics.precision_at_k)}
                  </td>
                  <td className="px-3 py-4 text-xs tabular-nums text-zinc-200">
                    {formatMetric(item.rerankedMetrics?.precision_at_k)}
                  </td>
                  <td className="px-3 py-4 text-xs tabular-nums text-zinc-400">
                    {formatMetric(item.metrics.ndcg_at_k)}
                  </td>
                  <td className="px-3 py-4 text-xs tabular-nums text-zinc-200">
                    {formatMetric(item.rerankedMetrics?.ndcg_at_k)}
                  </td>
                  <td className="px-3 py-4 text-xs tabular-nums text-zinc-400">
                    {formatLatency(item.total_latency_ms)}
                  </td>
                  <td className="pl-3 py-4 text-xs tabular-nums text-zinc-200">
                    {formatLatency(item.rerankedLatency)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <p className="text-[10px] leading-5 text-zinc-600">
        Report generated: {new Date(report.evaluation_timestamp).toLocaleString()}.
        This is an initial benchmark based on the labelled evaluation queries;
        results should be revalidated on a larger test set before making broad performance claims.
      </p>
    </div>
  )
}


// --------------------------------------------------
// COMING SOON PAGE
// --------------------------------------------------

function ComingSoonPage({
  page,
  onOpenDocuments,
}: {
  page: string
  onOpenDocuments: () => void
}) {
  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center rounded-2xl border border-white/[0.07] bg-[#11111a] p-10 text-center">
      <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-violet-500/10 text-violet-300">
        {page === 'AI Assistant' ? (
          <BrainCircuit size={28} />
        ) : (
          <Activity size={28} />
        )}
      </div>

      <h2 className="mt-6 text-2xl font-semibold">{page}</h2>

      <p className="mt-3 max-w-md text-sm leading-6 text-zinc-500">
        This workspace module is part of the SemanticAI roadmap. We will connect
        it to the backend in the next development stage.
      </p>

      <button
        onClick={onOpenDocuments}
        className="mt-7 rounded-xl bg-gradient-to-r from-violet-600 to-blue-600 px-5 py-3 text-sm font-medium transition hover:brightness-110"
      >
        Open Document Library
      </button>
    </div>
  )
}

// --------------------------------------------------

// MAIN APPLICATION
// --------------------------------------------------

function App() {
  const [activePage, setActivePage] = useState('Dashboard')
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [documentsLoading, setDocumentsLoading] = useState(true)
  const [apiStatus, setApiStatus] = useState<'online' | 'offline' | 'checking'>('checking')

  async function loadDocuments() {
    try {
      setDocumentsLoading(true)
      const data = await getDocuments()
      setDocuments(data)
    } catch (error) {
      console.error('Unable to load documents:', error)
    } finally {
      setDocumentsLoading(false)
    }
  }

  async function checkApiStatus() {
    try {
      const response = await fetch(`${API_BASE_URL}/health`)
      setApiStatus(response.ok ? 'online' : 'offline')
    } catch {
      setApiStatus('offline')
    }
  }

  useEffect(() => {
    void loadDocuments()
    void checkApiStatus()

    const interval = window.setInterval(() => {
      void checkApiStatus()
    }, 30000)

    return () => window.clearInterval(interval)
  }, [])

  const totalDocuments = documents.length

  const totalChunks = documents.reduce(
    (total, document) => total + (document.chunk_count || 0),
    0,
  )

  const totalStorage = documents.reduce(
    (total, document) => total + (document.size_bytes || 0),
    0,
  )

  const navigation = [
    {
      section: 'WORKSPACE',
      items: [
        { name: 'Dashboard', icon: LayoutDashboard },
        { name: 'Documents', icon: Files },
        { name: 'Semantic Search', icon: Search },
        { name: 'AI Assistant', icon: BrainCircuit },
      ],
    },
    {
      section: 'ANALYTICS',
      items: [
        { name: 'Model Evaluation', icon: Activity },
      ],
    },
  ]

  const getPageTitle = () => {
    if (activePage === 'Dashboard') return 'Overview'
    if (activePage === 'Documents') return 'Document Library'
    if (activePage === 'Semantic Search') return 'Semantic Search'
    if (activePage === 'AI Assistant') return 'AI Research Assistant'
    if (activePage === 'Model Evaluation') return 'Model Evaluation'
    return activePage
  }

  const getPageDescription = () => {
    if (activePage === 'Dashboard') {
      return 'Monitor your intelligent document search workspace.'
    }

    if (activePage === 'Documents') {
      return 'Upload, manage and explore your knowledge base.'
    }

    if (activePage === 'Semantic Search') {
      return 'Find relevant information using semantic and hybrid retrieval.'
    }

    if (activePage === 'AI Assistant') {
      return 'Ask questions and generate answers grounded in your documents.'
    }

    if (activePage === 'Model Evaluation') {
      return 'Measure and compare retrieval quality and system performance.'
    }

    return 'Explore your SemanticAI workspace.'
  }

  const pageContent = () => {
    if (activePage === 'Documents') {
      return (
<DocumentsPage />
      )
    }

    if (activePage === 'Semantic Search') {
      return <SemanticSearchPage />
    }

    if (activePage === 'AI Assistant') {
      return <AIAssistantPage />
    }

    if (activePage === 'Model Evaluation') {
      return <ModelEvaluationPage />
    }

    if (activePage === 'Dashboard') {
      return (
        <div className="space-y-7">
          {/* OVERVIEW METRICS */}

          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              title="Total Documents"
              value={totalDocuments.toString()}
              change="Knowledge base"
              icon={<Files size={19} />}
              subtitle="Uploaded documents"
            />

            <MetricCard
              title="Indexed Chunks"
              value={totalChunks.toLocaleString()}
              change="Vector database"
              icon={<Database size={19} />}
              subtitle="Searchable text segments"
            />

            <MetricCard
              title="Storage Used"
              value={formatSize(totalStorage)}
              change="Local storage"
              icon={<HardDrive size={19} />}
              subtitle="Document file size"
            />

            <MetricCard
              title="API Status"
              value={
                apiStatus === 'online'
                  ? 'Online'
                  : apiStatus === 'checking'
                    ? 'Checking'
                    : 'Offline'
              }
              change="FastAPI backend"
              icon={<Activity size={19} />}
              subtitle="Backend connectivity"
            />
          </section>

          {/* QUICK ACTIONS */}

          <section className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <button
              onClick={() => setActivePage('Documents')}
              className="group rounded-2xl border border-white/[0.07] bg-[#11111a] p-6 text-left transition hover:border-violet-500/30 hover:bg-violet-500/[0.03]"
            >
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300 transition group-hover:bg-violet-500/20">
                <Upload size={21} />
              </div>

              <h3 className="mt-5 font-semibold">
                Upload Documents
              </h3>

              <p className="mt-2 text-xs leading-5 text-zinc-500">
                Add PDF, DOCX and TXT files to your searchable knowledge base.
              </p>

              <div className="mt-5 flex items-center gap-2 text-xs text-violet-400">
                Open document library
                <ArrowUpRight size={14} />
              </div>
            </button>

            <button
              onClick={() => setActivePage('Semantic Search')}
              className="group rounded-2xl border border-white/[0.07] bg-[#11111a] p-6 text-left transition hover:border-blue-500/30 hover:bg-blue-500/[0.03]"
            >
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-500/15 text-blue-300 transition group-hover:bg-blue-500/20">
                <Search size={21} />
              </div>

              <h3 className="mt-5 font-semibold">
                Semantic Search
              </h3>

              <p className="mt-2 text-xs leading-5 text-zinc-500">
                Search your documents using meaning-based and hybrid retrieval.
              </p>

              <div className="mt-5 flex items-center gap-2 text-xs text-blue-400">
                Start searching
                <ArrowUpRight size={14} />
              </div>
            </button>

            <button
              onClick={() => setActivePage('AI Assistant')}
              className="group rounded-2xl border border-white/[0.07] bg-[#11111a] p-6 text-left transition hover:border-emerald-500/30 hover:bg-emerald-500/[0.03]"
            >
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-300 transition group-hover:bg-emerald-500/20">
                <Sparkles size={21} />
              </div>

              <h3 className="mt-5 font-semibold">
                AI Research Assistant
              </h3>

              <p className="mt-2 text-xs leading-5 text-zinc-500">
                Ask questions and receive context-aware answers with citations.
              </p>

              <div className="mt-5 flex items-center gap-2 text-xs text-emerald-400">
                Ask a question
                <ArrowUpRight size={14} />
              </div>
            </button>
          </section>

          {/* ANALYTICS AND AI ENGINE */}

          <section className="grid grid-cols-1 gap-5 xl:grid-cols-3">
            <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6 xl:col-span-2">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="font-semibold">
                    Workspace Activity
                  </h3>

                  <p className="mt-1 text-xs text-zinc-500">
                    Document and search activity overview
                  </p>
                </div>

                <span className="rounded-lg border border-white/[0.07] bg-white/[0.03] px-3 py-1.5 text-[10px] text-zinc-500">
                  Overview
                </span>
              </div>

              <div className="mt-7 h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={[
                      { day: 'Mon', searches: 0, documents: 0 },
                      { day: 'Tue', searches: 0, documents: 0 },
                      { day: 'Wed', searches: 0, documents: 0 },
                      { day: 'Thu', searches: 0, documents: 0 },
                      { day: 'Fri', searches: 0, documents: 0 },
                      { day: 'Sat', searches: 0, documents: 0 },
                      { day: 'Sun', searches: 0, documents: 0 },
                    ]}
                  >
                    <defs>
                      <linearGradient
                        id="searchGradient"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="#8b5cf6"
                          stopOpacity={0.3}
                        />
                        <stop
                          offset="100%"
                          stopColor="#8b5cf6"
                          stopOpacity={0}
                        />
                      </linearGradient>

                      <linearGradient
                        id="documentGradient"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="#3b82f6"
                          stopOpacity={0.25}
                        />
                        <stop
                          offset="100%"
                          stopColor="#3b82f6"
                          stopOpacity={0}
                        />
                      </linearGradient>
                    </defs>

                    <CartesianGrid
                      stroke="#272733"
                      strokeDasharray="3 3"
                      vertical={false}
                    />

                    <XAxis
                      dataKey="day"
                      stroke="#71717a"
                      tickLine={false}
                      axisLine={false}
                      tick={{ fontSize: 11 }}
                    />

                    <YAxis
                      stroke="#71717a"
                      tickLine={false}
                      axisLine={false}
                      tick={{ fontSize: 11 }}
                    />

                    <Tooltip
                      contentStyle={{
                        background: '#181824',
                        border: '1px solid #333344',
                        borderRadius: '12px',
                        color: '#fff',
                      }}
                    />

                    <Area
                      type="monotone"
                      dataKey="searches"
                      stroke="#8b5cf6"
                      strokeWidth={2}
                      fill="url(#searchGradient)"
                    />

                    <Area
                      type="monotone"
                      dataKey="documents"
                      stroke="#3b82f6"
                      strokeWidth={2}
                      fill="url(#documentGradient)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div className="mt-3 flex gap-6 text-xs text-zinc-400">
                <span className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-violet-500" />
                  Search queries
                </span>

                <span className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-blue-500" />
                  Documents
                </span>
              </div>
            </div>

            {/* AI ENGINE */}

            <div className="relative overflow-hidden rounded-2xl border border-violet-500/20 bg-gradient-to-br from-[#191329] via-[#12121d] to-[#11111a] p-6">
              <div className="absolute -right-12 -top-12 h-40 w-40 rounded-full bg-violet-600/10 blur-3xl" />

              <div className="relative">
                <div className="flex items-center justify-between">
                  <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300">
                    <BrainCircuit size={23} />
                  </div>

                  <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-[10px] text-emerald-400">
                    ACTIVE
                  </span>
                </div>

                <h3 className="mt-6 text-lg font-semibold">
                  AI Engine Status
                </h3>

                <p className="mt-2 text-xs leading-5 text-zinc-500">
                  Semantic retrieval and local language model services.
                </p>

                <div className="mt-7 space-y-4">
                  <EngineStatus name="BGE Embeddings" status="Configured" />
                  <EngineStatus name="FAISS Vector Search" status="Configured" />
                  <EngineStatus name="Hybrid Retrieval" status="Configured" />
                  <EngineStatus name="Cross-Encoder" status="Configured" />
                  <EngineStatus name="Qwen3 LLM" status="Configured" />
                </div>

                <div className="mt-7 rounded-xl border border-white/[0.07] bg-black/20 p-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-500">
                      Inference provider
                    </span>

                    <span className="font-medium text-violet-300">
                      Ollama Local
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* RECENT DOCUMENTS AND SEARCHES */}

          <section className="grid grid-cols-1 gap-5 xl:grid-cols-3">
            <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6 xl:col-span-2">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="font-semibold">
                    Recent Documents
                  </h3>

                  <p className="mt-1 text-xs text-zinc-500">
                    Your recently processed files
                  </p>
                </div>

                <button
                  onClick={() => setActivePage('Documents')}
                  className="text-xs text-violet-400 transition hover:text-violet-300"
                >
                  View all
                  <ArrowUpRight size={13} className="ml-1 inline" />
                </button>
              </div>

              <div className="mt-6 overflow-x-auto">
                <table className="w-full min-w-[540px] text-left">
                  <thead>
                    <tr className="border-b border-white/[0.07] text-[10px] uppercase tracking-wider text-zinc-600">
                      <th className="pb-4 font-medium">Document</th>
                      <th className="pb-4 font-medium">Size</th>
                      <th className="pb-4 font-medium">Chunks</th>
                      <th className="pb-4 font-medium">Status</th>
                    </tr>
                  </thead>

                  <tbody>
                    {documentsLoading ? (
                      <tr>
                        <td
                          colSpan={6}
                          className="py-8 text-center text-xs text-zinc-500"
                        >
                          Loading documents...
                        </td>
                      </tr>
                    ) : documents.length === 0 ? (
                      <tr>
                        <td
                          colSpan={6}
                          className="py-8 text-center text-xs text-zinc-500"
                        >
                          No documents uploaded yet.
                        </td>
                      </tr>
                    ) : (
                      documents.slice(0, 4).map((doc) => (
                        <tr
                          key={doc.document_id}
                          className="border-b border-white/[0.05] last:border-0"
                        >
                          <td className="py-4">
                            <div className="flex items-center gap-3">
                              <div
                                className={`flex h-9 w-9 items-center justify-center rounded-lg bg-white/[0.04] ${getFileColor(doc.file_type)}`}
                              >
                                <FileText size={18} />
                              </div>

                              <div>
                                <p className="text-xs font-medium text-zinc-200">
                                  {doc.filename}
                                </p>

                                <p className="mt-1 text-[10px] text-zinc-600">
                                  {doc.file_type}
                                </p>
                              </div>
                            </div>
                          </td>

                          <td className="py-4 text-xs text-zinc-400">
                            {formatSize(doc.size_bytes)}
                          </td>

                          <td className="py-4 text-xs text-zinc-400">
                            {doc.chunk_count}
                          </td>

                          <td className="py-4">
                            <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-1 text-[10px] text-emerald-400">
                              {doc.status}
                            </span>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            {/* RECENT SEARCHES */}

            <div className="rounded-2xl border border-white/[0.07] bg-[#11111a] p-6">
              <h3 className="font-semibold">
                Recent Searches
              </h3>

              <p className="mt-1 text-xs text-zinc-500">
                Search analytics will appear here
              </p>

              <div className="mt-6 flex flex-col items-center justify-center py-8 text-center">
                <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-violet-500/10 text-violet-400">
                  <Search size={21} />
                </div>

                <p className="mt-4 text-sm text-zinc-400">
                  No search history yet
                </p>

                <p className="mt-2 text-xs leading-5 text-zinc-600">
                  Search history will be available once query analytics are connected.
                </p>
              </div>

              <button
                onClick={() => setActivePage('Semantic Search')}
                className="mt-3 w-full rounded-xl border border-white/10 py-2.5 text-xs text-zinc-400 transition hover:border-violet-500/30 hover:text-violet-300"
              >
                Open Semantic Search
              </button>
            </div>
          </section>
        </div>
      )
    }

    return (
      <ComingSoonPage
        page={activePage}
        onOpenDocuments={() => setActivePage('Documents')}
      />
    )
  }

  return (
    <div className="min-h-screen bg-[#0b0b12] text-zinc-100">
      {/* SIDEBAR */}

      <aside className="fixed inset-y-0 left-0 z-40 hidden w-[250px] flex-col border-r border-white/[0.07] bg-[#0e0e16] lg:flex">
        <div className="flex h-[76px] items-center gap-3 border-b border-white/[0.07] px-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-600 to-blue-600 shadow-lg shadow-violet-950/30">
            <BrainCircuit size={22} className="text-white" />
          </div>

          <div>
            <h1 className="text-lg font-bold tracking-tight">
              SemanticAI
            </h1>
            <p className="text-[9px] tracking-[0.2em] text-zinc-500">
              DOCUMENT INTELLIGENCE
            </p>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-7">
          {navigation.map((group) => (
            <div key={group.section} className="mb-8">
              <p className="mb-3 px-3 text-[9px] font-semibold tracking-[0.18em] text-zinc-600">
                {group.section}
              </p>

              <div className="space-y-1">
                {group.items.map((item) => {
                  const Icon = item.icon
                  const isActive = activePage === item.name

                  return (
                    <button
                      key={item.name}
                      onClick={() => setActivePage(item.name)}
                      className={`flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-xs transition ${
                        isActive
                          ? 'border border-violet-500/20 bg-violet-500/10 font-medium text-violet-300'
                          : 'text-zinc-500 hover:bg-white/[0.04] hover:text-zinc-200'
                      }`}
                    >
                      <Icon size={17} />
                      {item.name}

                      {isActive && (
                        <span className="ml-auto h-1.5 w-1.5 rounded-full bg-violet-400" />
                      )}
                    </button>
                  )
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="border-t border-white/[0.07] p-4">
          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
            <div className="flex items-center gap-2">
              <span
                className={`h-2 w-2 rounded-full ${
                  apiStatus === 'online'
                    ? 'bg-emerald-400'
                    : apiStatus === 'checking'
                      ? 'bg-amber-400'
                      : 'bg-red-400'
                }`}
              />

              <span className="text-xs font-medium text-zinc-300">
                Backend {apiStatus}
              </span>
            </div>

            <p className="mt-2 text-[10px] leading-5 text-zinc-600">
              Local API connection status
            </p>
          </div>

          <div className="mt-4 flex items-center gap-3 px-2">
            <div className="flex h-9 w-9 items-center justify-center rounded-full bg-gradient-to-br from-violet-500 to-blue-500 text-xs font-semibold text-white">
              SA
            </div>

            <div>
              <p className="text-xs font-medium text-zinc-300">
                SemanticAI Workspace
              </p>
              <p className="mt-1 text-[10px] text-zinc-600">
                Local environment
              </p>
            </div>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="min-h-screen lg:pl-[250px]">
        {/* TOP HEADER */}

        <header className="sticky top-0 z-30 flex h-[76px] items-center justify-between border-b border-white/[0.07] bg-[#0b0b12]/90 px-5 backdrop-blur-xl sm:px-8">
          <div>
            <h2 className="text-sm font-semibold">
              {getPageTitle()}
            </h2>

            <p className="mt-1 hidden text-[10px] text-zinc-600 sm:block">
              {getPageDescription()}
            </p>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden items-center gap-2 rounded-full border border-white/[0.07] bg-white/[0.02] px-3 py-2 text-[10px] text-zinc-500 sm:flex">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Local AI Environment
            </span>

            <button
              onClick={() => {
                void loadDocuments()
                void checkApiStatus()
              }}
              className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.07] text-zinc-400 transition hover:bg-white/[0.05] hover:text-zinc-200"
              title="Refresh workspace"
              aria-label="Refresh workspace"
            >
              <RefreshCw size={15} />
            </button>
          </div>
        </header>

        {/* MOBILE NAVIGATION */}

        <div className="flex gap-2 overflow-x-auto border-b border-white/[0.07] px-5 py-3 lg:hidden">
          {navigation.flatMap((group) => group.items).map((item) => {
            const Icon = item.icon

            return (
              <button
                key={item.name}
                onClick={() => setActivePage(item.name)}
                className={`flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-[10px] transition ${
                  activePage === item.name
                    ? 'bg-violet-500/15 text-violet-300'
                    : 'bg-white/[0.03] text-zinc-500'
                }`}
              >
                <Icon size={14} />
                {item.name}
              </button>
            )
          })}
        </div>

        <div className="mx-auto max-w-[1600px] px-5 py-7 sm:px-8">
          {pageContent()}

          {/* FOOTER */}

          <footer className="mt-8 flex flex-col justify-between gap-2 border-t border-white/[0.07] py-5 text-[10px] text-zinc-600 sm:flex-row">
            <p>
              SemanticAI · Intelligent Document Intelligence Platform
            </p>

            <p>
              Powered by Local AI · Built with React and FastAPI
            </p>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App