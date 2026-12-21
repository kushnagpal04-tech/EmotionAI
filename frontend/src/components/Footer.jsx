import { GITHUB_URL } from '../emotions'

export default function Footer() {
  const name = import.meta.env.VITE_DEVELOPER_NAME
  return (
    <footer className="border-t border-white/10 px-5 py-8 text-center text-sm text-slate-400">
      <p className="font-display text-white">EmotionAI</p>
      <p>Emotion classification for English text with a Bidirectional GRU.</p>
      <p>Built with TensorFlow, FastAPI, React and Tailwind CSS.</p>
      {name && <p>Developed by {name}</p>}
      <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="underline">GitHub repository</a>
    </footer>
  )
}
