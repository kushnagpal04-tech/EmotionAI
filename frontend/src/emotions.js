import { CloudRain, Sun, Heart, Flame, Ghost, Sparkles } from 'lucide-react'

export const EMOTIONS = {
  sadness: { color: '#60a5fa', Icon: CloudRain },
  joy: { color: '#facc15', Icon: Sun },
  love: { color: '#f472b6', Icon: Heart },
  anger: { color: '#fb7185', Icon: Flame },
  fear: { color: '#a78bfa', Icon: Ghost },
  surprise: { color: '#2dd4bf', Icon: Sparkles },
}
export const GITHUB_URL = import.meta.env.VITE_GITHUB_URL || 'https://github.com'
