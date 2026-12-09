import { Download } from 'lucide-react'
import { useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import ocrBatchLog from '../../docs/ocr_batch.log?url&no-inline'
import basicSpellcheckReport from '../../docs/spellcheck_report_basic.log?url&no-inline'
import preprocessedSpellcheckReport from '../../docs/spellcheck_report_image_processing.log?url&no-inline'
import spellcheckComparison from '../../docs/spellcheck_total_non_dict_comparison.png?url&no-inline'
import wordCountComparison from '../../docs/spellcheck_total_words_comparison.png?url&no-inline'
import volume4ExampleScan from '../../docs/vol4-192.png?url&no-inline'
import summary from '../../llm_summary.md?raw'
import batchOcrScript from '../../scripts/batch_ocr.py?url&no-inline'
import chatScript from '../../scripts/chat_gray_books.py?url&no-inline'
import ingestScript from '../../scripts/ingest_gray_books_qdrant.py?url&no-inline'
import searchScript from '../../scripts/search_gray_books.py?url&no-inline'
import tesseractScript from '../../scripts/text_from_png.sh?url&no-inline'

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

function RagPipeline() {
  return (
    <>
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
    </>
  )
}

function ImageTextExtraction() {
  return (
    <article className="methodology-document" aria-labelledby="extraction-title">
      <h2 id="extraction-title">Volume 4 image and text extraction</h2>
      <p>As a case study example we will discuss how the images and text were extracted from Volume 4. Volume 4 of the Nimitz Gray Book covers 1 July through 31 December 1943. Its page scans were extracted from the PDF and processed through two optical character recognition (OCR) workflows.</p>

      <h3>Extracting the page images</h3>
      <p>
        <code>pdfimages</code> extracted 219 embedded scans from pages 2–220 of{' '}
        <code>NimitzGraybookVolume4Of81July1943-31December1943.pdf</code>. The scans were named{' '}
        <code>vol4-000.png</code> through <code>vol4-218.png</code>.
      </p>

      <h3>First pass with Tesseract</h3>
      <p>
        The <a href={tesseractScript} download="text_from_png.sh"><code>text_from_png.sh</code></a> script ran Tesseract directly on each PNG with{' '}
        <code>-l eng</code> for English recognition and produced 219 text files.
      </p>

      <h3>Batch OCR with image preprocessing</h3>
      <p>
        <a href={batchOcrScript} download="batch_ocr.py"><code>batch_ocr.py</code></a> used OpenCV to convert each scan to grayscale, double its size, reduce speckle with a median filter, and apply adaptive thresholding to produce a black-and-white image. It kept the text dark against a white background and added a white border.
      </p>
      <p>
        The script sent each preprocessed image to Tesseract for English recognition with <code>--psm 6</code>, which treats the image as a single block of text. It produced 219 UTF-8 text files and recorded progress and Tesseract diagnostics in{' '}
        <a href={ocrBatchLog} download="ocr_batch.log"><code>ocr_batch.log</code></a>.
      </p>
      <p>Both passes kept the original image filenames as the basis for the text filenames, so the same scan can be compared across the two outputs.</p>

      <h3>Comparing the OCR outputs</h3>
      <p>
        The python spellchecker library checked the text from each pass against an English dictionary. For each file, it recorded the total word count, the count and percentage of word occurrences missing from the dictionary, and the distinct flagged words. The check also flagged valid names and naval abbreviations such as Kiska and CinCPac.
      </p>
      <p>Download the example spellcheck reports for both OCR methods.</p>
      <ul>
        <li>
          <a href={basicSpellcheckReport} download="spellcheck_report_basic.log"><code>spellcheck_report_basic.log</code></a> (Basic Tesseract)
        </li>
        <li>
          <a href={preprocessedSpellcheckReport} download="spellcheck_report_image_processing.log"><code>spellcheck_report_image_processing.log</code></a> (Tesseract + Image Processing)
        </li>
      </ul>
      <figure className="methodology-figure">
        <a href={spellcheckComparison} target="_blank" rel="noreferrer" aria-label="Open the full-size comparison chart">
          <img
            src={spellcheckComparison}
            alt="Paired bar chart comparing non-dictionary word counts for basic Tesseract and Tesseract with image preprocessing across 219 files."
            width="3000"
            height="1800"
            loading="lazy"
          />
        </a>
        <figcaption>
          Tesseract with image preprocessing (orange) produced more non-dictionary words on 161 of 219 files than the direct Tesseract pass (blue).
        </figcaption>
      </figure>
      <figure className="methodology-figure">
        <a href={wordCountComparison} target="_blank" rel="noreferrer" aria-label="Open the full-size total word count chart">
          <img
            src={wordCountComparison}
            alt="Paired bar chart of total words extracted per file by Basic Tesseract and Tesseract with image preprocessing."
            width="3000"
            height="1800"
            loading="lazy"
          />
        </a>
        <figcaption>
          Tesseract + Image Processing (orange) extracted 77,374 words across 219 scans, 3,518 more than Basic Tesseract (blue).
        </figcaption>
      </figure>

      <h3>Why preprocessing was chosen</h3>
      <div className="methodology-example">
        <div>
          <p>
            Image preprocessing significantly increased the ability of Tesseract to extract words from the images. 
            In one example, page 192 of Volume 4, basic Tesseract was unable to extract any words from the image.
          </p>
        </div>
        <figure className="methodology-figure">
          <a href={volume4ExampleScan} target="_blank" rel="noreferrer" aria-label="Open the full-size Volume 4 example scan">
            <img
              src={volume4ExampleScan}
              alt="Volume 4 scan showing black typewritten text on red paper."
              width="1199"
              height="1589"
              loading="lazy"
            />
          </a>
          <figcaption><code>vol4-192.png</code>, the original scan.</figcaption>
        </figure>
      </div>
    </article>
  )
}

const tabs = [
  { id: 'rag-pipeline', label: 'RAG pipeline', Content: RagPipeline },
  { id: 'image-text-extraction', label: 'Image and text extraction', Content: ImageTextExtraction },
]

export default function Methodology() {
  const [activeTab, setActiveTab] = useState(tabs[0].id)
  const tabButtons = useRef([])

  function handleTabKey(event, index) {
    const destinations = {
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      ArrowRight: (index + 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }
    const next = destinations[event.key]
    if (next === undefined) return

    event.preventDefault()
    setActiveTab(tabs[next].id)
    tabButtons.current[next]?.focus()
  }

  return (
    <div className="methodology-page">
      <div className="intro">
        <h1>Methodology</h1>
        <p className="intro-text">How the archive’s scans were converted to text, indexed, and used to answer questions with citations.</p>
        <p className="intro-text">
          You can find the Gray Books Archive source code in the{' '}
          <a href="https://github.com/bfhcodehacker/projectgraybook" target="_blank" rel="noreferrer">project’s GitHub repository</a>.
        </p>
      </div>
      <div className="methodology-tabs" role="tablist" aria-label="Methodology sections">
        {tabs.map(({ id, label }, index) => (
          <button
            key={id}
            type="button"
            role="tab"
            id={`${id}-tab`}
            aria-controls={`${id}-panel`}
            aria-selected={activeTab === id}
            tabIndex={activeTab === id ? 0 : -1}
            ref={(button) => { tabButtons.current[index] = button }}
            onClick={() => setActiveTab(id)}
            onKeyDown={(event) => handleTabKey(event, index)}
          >
            {label}
          </button>
        ))}
      </div>
      {tabs.map(({ id, Content }) => (
        <div
          key={id}
          id={`${id}-panel`}
          role="tabpanel"
          aria-labelledby={`${id}-tab`}
          hidden={activeTab !== id}
          tabIndex={0}
        >
          <Content />
        </div>
      ))}
    </div>
  )
}
