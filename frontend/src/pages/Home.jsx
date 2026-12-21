import { useRef, useState } from 'react'
import Hero from '../components/Hero'
import Workspace from '../components/Workspace'
import Results from '../components/Results'
import About from '../components/About'
import { predictEmotion } from '../services/api'

export default function Home() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const request = useRef(null)

  const reset = () => { request.current?.abort(); setResult(null); setError(''); setLoading(false) }
  const edit = (value) => { reset(); setText(value) }

  async function analyse() {
    if (!text.trim()) return
    reset()
    const controller = new AbortController()
    request.current = controller
    setLoading(true)
    try {
      const data = await predictEmotion(text.trim(), controller.signal)
      if (!controller.signal.aborted) setResult(data)
    } catch (e) {
      if (!controller.signal.aborted) setError(e.message)
    } finally {
      if (!controller.signal.aborted) setLoading(false)
    }
  }

  return (
    <main id="home" className="mx-auto max-w-6xl px-5">
      <Hero active={result?.predicted_emotion} />
      <section id="detect">
        <Workspace text={text} setText={edit} onAnalyse={analyse} onClear={() => edit('')} loading={loading} error={error} />
        {result && <Results result={result} />}
      </section>
      <About />
    </main>
  )
}
