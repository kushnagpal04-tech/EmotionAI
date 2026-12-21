const TOPICS = [
  ['Emotion classification', 'The model reads a sentence and chooses among sadness, joy, love, anger, fear and surprise.'],
  ['Tokenization', 'Text is cleaned, then each word becomes its number from the training vocabulary. Unfamiliar words share one “unknown” number.'],
  ['Padding', 'The network expects 50 numbers. Shorter sentences get zeros at the end; longer ones are cut after the 50th word.'],
  ['What is a BiGRU?', 'A GRU reads words in order and keeps a memory of what matters. A bidirectional GRU reads both forwards and backwards.'],
  ['Prediction', 'An embedding layer feeds two BiGRU layers, then a final layer scores all six emotions. The highest score wins.'],
  ['Confidence', 'Scores add up to 100%. Confidence is the winner’s share, not a guarantee that it is right.'],
]
const FLOW = ['Your text', '50 token IDs', 'Embedding (300)', 'BiGRU (128)', 'BiGRU (64)', '6 probabilities']

export default function About() {
  return (
    <section id="about" className="py-16">
      <h2 className="text-3xl font-bold">How the model works</h2>
      <ol className="mt-6 flex flex-col gap-2 md:flex-row">
        {FLOW.map((step) => <li key={step} className="flex-1 rounded-lg border-l-2 border-violet-500 bg-white/5 p-3 text-sm">{step}</li>)}
      </ol>
      <div className="mt-8 grid gap-x-10 gap-y-7 sm:grid-cols-2 lg:grid-cols-3">
        {TOPICS.map(([title, body]) => <div key={title}><h3 className="mb-2 text-lg">{title}</h3><p className="text-slate-400">{body}</p></div>)}
      </div>
    </section>
  )
}
