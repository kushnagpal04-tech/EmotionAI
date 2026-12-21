const BASE = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')

export async function predictEmotion(text, signal) {
  if (!BASE) throw new Error('The API address is missing. Set VITE_API_URL and restart.')
  let response
  try {
    response = await fetch(`${BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input_text: text, top_k: 6 }),
      signal: AbortSignal.any([signal, AbortSignal.timeout(90000)]),
    })
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error('Could not reach the API. Check that the backend is running, then try again.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = data?.detail
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join('. ') : detail
    throw new Error(message || `The API returned an error (${response.status}).`)
  }
  if (!data?.probabilities) throw new Error('The API sent an unexpected response.')
  return data
}
