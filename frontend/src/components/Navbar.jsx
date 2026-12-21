import { AudioLines, GitBranch } from 'lucide-react'
import { GITHUB_URL } from '../emotions'

export default function Navbar() {
  return (
    <header className="sticky top-0 z-20 border-b border-white/10 bg-navy/70 backdrop-blur-xl">
      <nav className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3">
        <a href="#home" className="flex items-center gap-2 font-display font-bold text-white"><AudioLines className="text-violet-400" />EmotionAI</a>
        <div className="flex items-center gap-4 text-sm sm:gap-7">
          <a href="#home">Home</a>
          <a href="#about">About</a>
          <a href={GITHUB_URL} target="_blank" rel="noreferrer" aria-label="GitHub" className="btn border border-white/15 !px-3 !py-2">
            <GitBranch size={16} /><span className="hidden sm:inline">GitHub</span>
          </a>
        </div>
      </nav>
    </header>
  )
}
