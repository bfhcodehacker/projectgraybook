import { useEffect, useRef, useState } from 'react'

export default function PageImageDialog({ page, onClose }) {
  const dialog = useRef(null)
  const [status, setStatus] = useState('loading')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const modal = dialog.current
    modal.showModal()
    return () => modal.close()
  }, [])

  function dismiss() {
    dialog.current.close()
    onClose()
  }

  function retry() {
    setStatus('loading')
    setAttempt((count) => count + 1)
  }

  const imageUrl = attempt ? `${page.page_image_url}?retry=${attempt}` : page.page_image_url

  return (
    <dialog className="page-image-dialog" ref={dialog} aria-labelledby="page-image-title" onCancel={(event) => {
      event.preventDefault()
      dismiss()
    }}>
      <header className="page-image-dialog-header">
        <h2 id="page-image-title">Volume {page.volume} · Page {page.page_number}</h2>
        <button className="new-chat" type="button" onClick={dismiss}>Close</button>
      </header>
      <div className="page-image-dialog-body" role="region" aria-label="Page scan" tabIndex={0}>
        {status === 'loading' && <p role="status">Loading page image…</p>}
        {status === 'error' && <div className="chat-error">
          <p role="alert">The page image could not be loaded.</p>
          <button type="button" onClick={retry}>Retry</button>
        </div>}
        <img
          key={imageUrl}
          src={imageUrl}
          alt={`Gray Books scan for Volume ${page.volume}, page ${page.page_number}`}
          hidden={status !== 'loaded'}
          onLoad={() => setStatus('loaded')}
          onError={() => setStatus('error')}
        />
      </div>
    </dialog>
  )
}
