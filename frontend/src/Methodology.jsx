import { Download } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import summary from '../../llm_summary.md?raw'
import chatScript from '../../scripts/chat_gray_books.py?url&no-inline'
import ingestScript from '../../scripts/ingest_gray_books_qdrant.py?url&no-inline'
import searchScript from '../../scripts/search_gray_books.py?url&no-inline'

const scripts = [
  { name: 'chat_gray_books.py', url: chatScript },
  { name: 'ingest_gray_books_qdrant.py', url: ingestScript },
  { name: 'search_gray_books.py', url: searchScript },
]

const headings = {
  h1: ({ children }) => <h2>{children}</h2>,
  h2: ({ children }) => <h3>{children}</h3>,
  h3: ({ children }) => <h4>{children}</h4>,
  pre: ({ children }) => <pre tabIndex={0}>{children}</pre>,
}

export default function Methodology() {
  return (
    <div className="methodology-page">
      <div className="intro">
        <h1>Methodology</h1>
        <p className="intro-text">How the archive was indexed and how the original chatbot retrieves and cites its sources.</p>
        <p className="intro-text">
          You can find the Gray Books Archive source code in the{' '}
          <a href="https://github.com/bfhcodehacker/projectgraybook" target="_blank" rel="noreferrer">project’s GitHub repository</a>.
        </p>
      </div>
      <section className="methodology-document methodology-scripts" aria-labelledby="scripts-title">
        <h2 id="scripts-title">Original CPU-optimized scripts</h2>
        <p>The search and chat scripts use the 384-dimensional Qdrant index built by the ingestion script.</p>
        <ul>
          {scripts.map(({ name, url }) => (
            <li key={name}>
              <a href={url} download={name}>
                <Download size={15} aria-hidden="true" />
                <code>{name}</code>
              </a>
            </li>
          ))}
        </ul>
      </section>
      <article className="methodology-document" aria-label="Gray Books RAG system documentation">
        <ReactMarkdown skipHtml components={headings}>{summary}</ReactMarkdown>
      </article>
    </div>
  )
}
