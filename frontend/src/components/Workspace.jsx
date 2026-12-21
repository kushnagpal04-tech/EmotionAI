import { Loader2, Wand2, X } from 'lucide-react'

const EXAMPLES = ['I am feeling very happy today', 'I feel so sad and alone', 'I feel loved',
  'I am furious at him', 'I am terrified of the dark', 'I am amazed and shocked']

export default function Workspace({ text, setText, onAnalyse, onClear, loading, error }) {
  return (
    <form className="glass p-5 sm:p-8" onSubmit={(e) => { e.preventDefault(); onAnalyse() }}>
      <label htmlFor="text" className="font-display text-xl text-white">What’s on your mind?</label>
      <textarea id="text" value={text} maxLength={1000} rows={5} onChange={(e) => setText(e.target.value)}
        placeholder="Write something here to discover its emotion..."
        className="mt-4 w-full resize-y rounded-2xl border border-white/10 bg-black/30 p-4 text-lg placeholder:text-slate-500" />
      <p className="text-right text-sm text-slate-500">{text.length} / 1000</p>
      <div className="my-4 flex flex-wrap gap-2">
        {EXAMPLES.map((example) => (
          <button type="button" key={example} onClick={() => setText(example)}
            className="rounded-full border border-white/10 px-3 py-1.5 text-sm hover:border-violet-400">{example}</button>
        ))}
      </div>
      <div className="flex gap-3">
        <button disabled={loading || !text.trim()} className="btn flex-1 bg-gradient-to-r from-violet-600 to-blue-600 text-white sm:flex-none">
          {loading ? <Loader2 className="animate-spin" size={18} /> : <Wand2 size={18} />}
          {loading ? 'Analysing…' : 'Analyse Emotion'}
        </button>
        <button type="button" onClick={onClear} disabled={!text} className="btn border border-white/15"><X size={18} />Clear</button>
      </div>
      {loading && <p className="mt-3 text-sm text-slate-400">A sleeping server can take about a minute to wake.</p>}
      {error && <p role="alert" className="mt-4 rounded-xl border border-rose-400/30 bg-rose-500/10 p-3 text-rose-200">{error}</p>}
    </form>
  )
}
