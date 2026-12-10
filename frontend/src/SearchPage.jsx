import { useEffect, useRef, useState } from 'react'
import { ChevronDown, Image, Search } from 'lucide-react'
import PageImageDialog from './PageImageDialog'
import VolumeYearFields from './VolumeYearFields'

const PREVIEW_LENGTH = 440
const RESULT_LIMITS = [10, 25, 50, 100]

function SearchResult({ result, onViewPage }) {
  const { volume, page_number, oahu_date, entry_type, originator, dtg, excerpt, page_image_url, rerank_score } = result
  const metadata = [oahu_date, entry_type.replaceAll('_', ' '), originator, dtg].filter(Boolean)

  return (
    <article className="archive-search-result">
      <header className="archive-search-result-header">
        <h3>Volume {volume} · Page {page_number}</h3>
        {page_image_url && (
          <a className="archive-search-page-link" href={page_image_url} aria-haspopup="dialog"
            aria-label={`View page image for Volume ${volume}, page ${page_number}`} onClick={(event) => {
              if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
              event.preventDefault()
              event.currentTarget.focus({ preventScroll: true })
              onViewPage(result)
            }}>
            View page image <Image size={14} aria-hidden="true" />
          </a>
        )}
      </header>
      <p className="archive-search-meta">
        {metadata.join(' · ')}
        {Number.isFinite(rerank_score) && <> · Relevance score <strong>{rerank_score.toFixed(2)}</strong></>}
      </p>
      {excerpt.length > PREVIEW_LENGTH ? (
        <details className="archive-search-excerpt">
          <summary>
            <span className="archive-search-preview">{excerpt.slice(0, PREVIEW_LENGTH).trimEnd()}…</span>
            <span className="archive-search-expand">Full excerpt <ChevronDown size={15} aria-hidden="true" /></span>
          </summary>
          <blockquote>{excerpt}</blockquote>
        </details>
      ) : <blockquote>{excerpt}</blockquote>}
    </article>
  )
}

export default function SearchPage({ active }) {
  const [query, setQuery] = useState('')
  const [filters, setFilters] = useState({ volume: '', year: '', entry_type: '' })
  const [limit, setLimit] = useState(RESULT_LIMITS[0])
  const [response, setResponse] = useState(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [selectedPage, setSelectedPage] = useState(null)
  const activeRequest = useRef(null)

  useEffect(() => () => activeRequest.current?.abort(), [])

  useEffect(() => {
    if (!active) setSelectedPage(null)
  }, [active])

  async function submit(event) {
    event.preventDefault()
    const searchQuery = query.trim()
    if (!searchQuery || activeRequest.current) return

    const controller = new AbortController()
    activeRequest.current = controller
    setResponse(null)
    setError('')
    setPending(true)

    try {
      const result = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: searchQuery,
          limit,
          filters: {
            volume: Number(filters.volume) || null,
            year: Number(filters.year) || null,
            entry_type: filters.entry_type || null,
          },
        }),
        signal: controller.signal,
      })
      const data = await result.json().catch(() => null)
      if (!result.ok || !Array.isArray(data?.results)) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : 'The archive search could not complete. Try again in a moment.')
      }
      if (!controller.signal.aborted) setResponse(data)
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(err instanceof TypeError ? 'Could not connect to the archive. Try again in a moment.' : err.message)
      }
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null
      if (!controller.signal.aborted) setPending(false)
    }
  }

  const matchCount = response?.results.length ?? 0

  return (
    <div className="archive-search-page">
      <div className="intro">
        <h1>Archive search</h1>
        <p className="intro-text">Find Gray Book excerpts by ship, operation, or topic. Hybrid search combines keyword and semantic matches.</p>
      </div>
      <form className="archive-search-form" role="search" aria-label="Search the Gray Books" onSubmit={submit}>
        <label htmlFor="archive-query">Search the Gray Books</label>
        <div className="archive-search-input">
          <input
            id="archive-query"
            type="search"
            value={query}
            maxLength={2000}
            placeholder="e.g. Task Force 16 at Midway"
            onChange={(event) => setQuery(event.target.value)}
          />
          <button className="send" type="submit" disabled={!query.trim() || pending}>
            <Search size={16} aria-hidden="true" /> Search
          </button>
        </div>
        <div className="archive-search-filters">
          <VolumeYearFields filters={filters} setFilters={setFilters} />
          <label>
            Record type
            <select value={filters.entry_type} onChange={(event) => setFilters({ ...filters, entry_type: event.target.value })}>
              <option value="">All record types</option>
              <option value="situation_summary">Situation summary</option>
              <option value="dispatch">Dispatch</option>
            </select>
          </label>
          <label>
            Results per search
            <select value={limit} onChange={(event) => setLimit(Number(event.target.value))}>
              {RESULT_LIMITS.map((count) => <option key={count} value={count}>{count}</option>)}
            </select>
          </label>
        </div>
      </form>

      <div className="archive-search-status" role="status">
        {pending && <p className="pending"><span aria-hidden="true" /> Searching the Gray Books…</p>}
        {response && (matchCount ? (
          <h2>{matchCount} {matchCount === 1 ? 'match' : 'matches'} for “{response.query}”</h2>
        ) : <p>No matches for “{response.query}”. Try different keywords or broaden your filters.</p>)}
        {Number.isFinite(response?.results[0]?.rerank_score) && (
          <p className="archive-search-relevance-help">Within this search, a higher relevance score indicates a stronger match.</p>
        )}
      </div>
      {error && <div className="chat-error"><p role="alert">{error}</p></div>}
      {matchCount > 0 && (
        <ul className="archive-search-results" aria-label="Search results">
          {response.results.map((result) => (
            <li key={result.id}><SearchResult result={result} onViewPage={setSelectedPage} /></li>
          ))}
        </ul>
      )}
      {active && selectedPage && (
        <PageImageDialog key={selectedPage.page_image_url} page={selectedPage} onClose={() => setSelectedPage(null)} />
      )}
    </div>
  )
}
