import { StrictMode, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import ReactMarkdown from 'react-markdown'
import { Anchor, ArrowRight, ArrowUp, ArrowUpRight, BookOpen, ChevronDown, FileText, Plus, Search, SlidersHorizontal } from 'lucide-react'
import Methodology from './Methodology'
import PageImageDialog, { PageImageLink } from './PageImageDialog'
import SearchPage from './SearchPage'
import VolumeYearFields from './VolumeYearFields'
import '@fontsource-variable/inter'
import '@fontsource/dm-serif-display/latin-400.css'
import './styles.css'

const VOLUMES_URL = 'https://www.ibiblio.org/anrs/graybook.html'
const ARCHIVE_URL = 'https://www.usnwcarchives.org/repositories/2/digital_objects/22'
const PHOTO_URL = 'https://commons.wikimedia.org/wiki/File:USS_Enterprise_(CV-6)_underway_in_the_Pacific_Ocean,_in_June_1941_(80-G-K-14254).jpg'
const METHODOLOGY_PATH = '/methodology'
const SEARCH_PATH = '/search'
const PAGE_TITLES = {
  '/': 'Gray Books Archive',
  [SEARCH_PATH]: 'Archive search · Gray Books Archive',
  [METHODOLOGY_PATH]: 'Methodology · Gray Books Archive',
}
const EMPTY_FILTERS = { volume: '', year: '' }
const EXAMPLES = [
  'What did the Gray Books report about Midway?',
  'When did Marines land on Guadalcanal?',
  'What was reported after the attack on Pearl Harbor?',
]

function currentPage() {
  const path = window.location.pathname.replace(/\/$/, '')
  return Object.hasOwn(PAGE_TITLES, path) ? path : '/'
}

function Masthead({ page, navigate }) {
  return (
    <header className="masthead">
      <div className="frame masthead-inner">
        <a className="brand" href="/" onClick={navigate}>
          <span className="brand-mark"><Anchor size={20} strokeWidth={1.65} aria-hidden="true" /></span> Gray Books Archive
        </a>
        <nav className="masthead-nav" aria-label="Main navigation">
          <a href="/" onClick={navigate} aria-current={page === '/' ? 'page' : undefined}>Archive chat</a>
          <a href={SEARCH_PATH} onClick={navigate} aria-current={page === SEARCH_PATH ? 'page' : undefined}>Search</a>
          <a href={METHODOLOGY_PATH} onClick={navigate} aria-current={page === METHODOLOGY_PATH ? 'page' : undefined}>Methodology</a>
          <a href={VOLUMES_URL} target="_blank" rel="noreferrer">Original volumes <ArrowUpRight size={15} aria-hidden="true" /></a>
        </nav>
      </div>
    </header>
  )
}

function ArchiveCard() {
  return (
    <aside className="archive-card" aria-labelledby="collection-title">
      <figure className="archive-photo">
        <img src="/enterprise.webp" alt="USS Enterprise underway in the Pacific" width="960" height="635" />
        <figcaption>
          <a href={PHOTO_URL} target="_blank" rel="noreferrer">
            USS Enterprise (CV-6), June 1941 <ArrowUpRight size={13} aria-hidden="true" />
          </a>
        </figcaption>
      </figure>
      <div className="archive-body">
        <h2 id="collection-title">The collection</h2>
        <p>Situation summaries, command decisions, and dispatches from the Pacific Fleet headquarters at Pearl Harbor.</p>
        <dl className="archive-facts">
          <div><dt>Coverage</dt><dd>1941–1945</dd></div>
          <div><dt>Holdings</dt><dd>8 volumes</dd></div>
        </dl>
        <a className="archive-link" href={ARCHIVE_URL} target="_blank" rel="noreferrer">
          Naval War College Archives <ArrowUpRight size={15} aria-hidden="true" />
        </a>
      </div>
    </aside>
  )
}

function Sources({ sources, onViewPage }) {
  if (!sources.length) return null

  return (
    <details className="source-list">
      <summary><BookOpen size={15} aria-hidden="true" /> Gray Book excerpts ({sources.length}) <ChevronDown size={15} aria-hidden="true" /></summary>
      <div className="source-items">
        {sources.map((source) => (
          <details className="source-item" key={source.id}>
            <summary>
              <span className="source-label">Vol. {source.volume} · Page {source.page_number}</span>
              <span className="source-date">{source.oahu_date}</span>
              <ChevronDown size={15} aria-hidden="true" />
            </summary>
            <div className="source-content">
              <p className="source-meta">{[source.entry_type.replaceAll('_', ' '), source.originator, source.dtg].filter(Boolean).join(' · ')}</p>
              <PageImageLink page={source} onViewPage={onViewPage} />
              <blockquote>{source.excerpt}</blockquote>
            </div>
          </details>
        ))}
      </div>
    </details>
  )
}

function Conversation({ turns, pending, error, retry, onViewPage }) {
  return (
    <div className="conversation" role="log" aria-label="Conversation" aria-live="polite">
      {turns.map((turn) => (
        <div className="exchange" key={turn.id}>
          <div className="user-message">
            <span className="speaker">You</span>
            <p>{turn.question}</p>
          </div>
          {turn.answer && (
            <div className="assistant-message">
              <span className="speaker"><BookOpen size={15} aria-hidden="true" /> Gray Books</span>
              <div className="answer-text">
                <ReactMarkdown skipHtml components={{ a: ({ children }) => <span>{children}</span> }}>
                  {turn.answer}
                </ReactMarkdown>
              </div>
              <Sources sources={turn.sources} onViewPage={onViewPage} />
            </div>
          )}
        </div>
      ))}
      {pending && <p className="pending"><span aria-hidden="true" /> Searching the Gray Books…</p>}
      {error && (
        <div className="chat-error">
          <p role="alert">{error}</p>
          <button type="button" onClick={retry}>Retry <ArrowRight size={14} aria-hidden="true" /></button>
        </div>
      )}
    </div>
  )
}

function ArchiveFilters({ filters, setFilters }) {
  const active = Number(Boolean(filters.volume)) + Number(Boolean(filters.year))

  return (
    <details className="filters">
      <summary><SlidersHorizontal size={15} aria-hidden="true" /> Filters{active ? ` (${active})` : ''} <ChevronDown size={13} aria-hidden="true" /></summary>
      <div className="filter-panel">
        <VolumeYearFields filters={filters} setFilters={setFilters} />
        {active > 0 && <button className="reset-filters" type="button" onClick={() => setFilters(EMPTY_FILTERS)}>Clear filters</button>}
      </div>
    </details>
  )
}

function App() {
  const [page, setPage] = useState(currentPage)
  const [draft, setDraft] = useState('')
  const [turns, setTurns] = useState([])
  const [filters, setFilters] = useState(EMPTY_FILTERS)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [selectedPage, setSelectedPage] = useState(null)
  const scrollArea = useRef(null)
  const composer = useRef(null)
  const activeRequest = useRef(null)
  const nextTurnId = useRef(0)
  const mainContent = useRef(null)
  const focusAfterNavigation = useRef(false)

  useEffect(() => {
    function syncPage() {
      focusAfterNavigation.current = true
      setSelectedPage(null)
      setPage(currentPage())
    }

    window.addEventListener('popstate', syncPage)
    return () => window.removeEventListener('popstate', syncPage)
  }, [])

  useEffect(() => {
    document.title = PAGE_TITLES[page]
    if (focusAfterNavigation.current) {
      mainContent.current?.focus({ preventScroll: true })
      focusAfterNavigation.current = false
    }
  }, [page])

  useEffect(() => {
    if ((pending || error) && scrollArea.current) {
      scrollArea.current.scrollTop = scrollArea.current.scrollHeight
    }
  }, [pending, error])

  useEffect(() => () => activeRequest.current?.abort(), [])

  function navigate(event) {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return

    event.preventDefault()
    const destination = event.currentTarget.pathname
    if (destination === page) return

    window.history.pushState(null, '', destination)
    window.scrollTo(0, 0)
    focusAfterNavigation.current = true
    setSelectedPage(null)
    setPage(destination)
  }

  async function send(text, retryId) {
    const question = text.trim()
    if (!question || activeRequest.current) return

    const controller = new AbortController()
    activeRequest.current = controller
    const id = retryId ?? nextTurnId.current++
    if (retryId === undefined) {
      setTurns((current) => [...current.filter((turn) => turn.answer), { id, question }])
      setDraft('')
    }
    setPending(true)
    setError('')

    try {
      const history = turns.filter((turn) => turn.answer).slice(-2).map((turn) => ({
        question: turn.cleanedQuestion,
        answer: turn.answer.slice(0, 16000),
      }))
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          history,
          filters: { volume: Number(filters.volume) || null, year: Number(filters.year) || null },
        }),
        signal: controller.signal,
      })
      const data = await response.json().catch(() => null)
      if (!response.ok || !data?.answer) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : 'The archive could not respond. Try again in a moment.')
      }
      if (activeRequest.current === controller) {
        setTurns((current) => current.map((turn) => (
          turn.id === id ? { ...turn, answer: data.answer, sources: data.sources, cleanedQuestion: data.question } : turn
        )))
      }
    } catch (err) {
      if (activeRequest.current === controller) {
        setError(err instanceof TypeError ? 'Could not connect to the archive. Try again in a moment.' : err.message)
      }
    } finally {
      if (activeRequest.current === controller) {
        activeRequest.current = null
        setPending(false)
      }
    }
  }

  function newChat() {
    activeRequest.current?.abort()
    activeRequest.current = null
    setTurns([])
    setPending(false)
    setError('')
    setDraft('')
    setFilters(EMPTY_FILTERS)
    composer.current?.focus()
  }

  return (
    <>
      <Masthead page={page} navigate={navigate} />
      <main className="frame" ref={mainContent} tabIndex={-1}>
        {page === METHODOLOGY_PATH && <Methodology />}
        <div hidden={page !== SEARCH_PATH}><SearchPage onViewPage={setSelectedPage} /></div>
        <div hidden={page !== '/'}>
          <div className="intro">
            <p className="eyebrow">Pacific Fleet Command Summary</p>
            <h1>The Gray Books</h1>
            <p className="intro-text">Explore Admiral Nimitz’s wartime records with answers cited to the original pages.</p>
          </div>
          <div className="workspace">
            <section className="chat-card" aria-labelledby="chat-title">
              <header className="chat-header">
                <h2 id="chat-title"><BookOpen size={19} strokeWidth={1.7} aria-hidden="true" /> Archive chat</h2>
                <button className="new-chat" type="button" onClick={newChat}><Plus size={16} aria-hidden="true" /> New chat</button>
              </header>
              <div className="scroll-area" ref={scrollArea}>
                {turns.length ? (
                  <Conversation turns={turns} pending={pending} error={error} onViewPage={setSelectedPage} retry={() => {
                    const last = turns.at(-1)
                    send(last.question, last.id)
                  }} />
                ) : (
                  <div className="welcome">
                    <span className="welcome-mark"><Search size={23} strokeWidth={1.55} aria-hidden="true" /></span>
                    <h3>What would you like to research?</h3>
                    <p>Start with a ship, a battle, or a date.</p>
                    <ul className="examples" aria-label="Suggested questions">
                      {EXAMPLES.map((example) => (
                        <li key={example}><button type="button" onClick={() => send(example)}>
                          <FileText size={15} strokeWidth={1.65} aria-hidden="true" />
                          <span>{example}</span><ArrowUpRight size={15} aria-hidden="true" />
                        </button></li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
              <form className="compose-area" onSubmit={(event) => { event.preventDefault(); send(draft) }}>
                <div className="composer">
                  <label className="visually-hidden" htmlFor="question">Ask a question about the Gray Books</label>
                  <textarea id="question" ref={composer} value={draft} rows={2} maxLength={2000}
                    placeholder="Ask about the Gray Books…" onChange={(event) => setDraft(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                        event.preventDefault()
                        send(draft)
                      }
                    }} />
                  <div className="composer-tools">
                    <ArchiveFilters filters={filters} setFilters={setFilters} />
                    <button className="send" type="submit" disabled={!draft.trim() || pending}>Send <ArrowUp size={16} aria-hidden="true" /></button>
                  </div>
                </div>
              </form>
            </section>
            <ArchiveCard />
          </div>
        </div>
        {selectedPage && (
          <PageImageDialog key={selectedPage.page_image_url} page={selectedPage} onClose={() => setSelectedPage(null)} />
        )}
      </main>
    </>
  )
}

createRoot(document.getElementById('root')).render(<StrictMode><App /></StrictMode>)
