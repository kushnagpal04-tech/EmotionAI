import { motion } from 'framer-motion'
import { PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer, Tooltip } from 'recharts'
import { EMOTIONS } from '../emotions'

export default function Results({ result }) {
  const { predicted_emotion: top, confidence, probabilities, truncated, all_words_unknown: unknown } = result
  const { color, Icon } = EMOTIONS[top]
  return (
    <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} aria-live="polite" className="mt-6 space-y-6">
      <div className="glass flex flex-wrap items-center gap-5 p-6" style={{ borderColor: color, boxShadow: `0 0 50px -20px ${color}` }}>
        <Icon size={52} style={{ color }} />
        <div className="min-w-0 flex-1">
          <h2 className="text-4xl font-bold capitalize">{top}</h2>
          <p className="break-words text-slate-400">“{result.input_text}”</p>
        </div>
        <p className="font-display text-4xl text-white">{confidence.toFixed(2)}%<span className="block text-sm text-slate-400">confidence</span></p>
      </div>
      {unknown && <p className="rounded-xl bg-amber-500/15 p-3 text-amber-200">None of these words are in the model’s vocabulary, so this result isn’t meaningful. Try plain English.</p>}
      {truncated && <p className="rounded-xl bg-amber-500/15 p-3 text-amber-200">Only the first 50 words were analysed.</p>}
      <div className="grid gap-6 lg:grid-cols-2">
        <ul className="glass space-y-4 p-6">
          {probabilities.map(({ emotion, probability }) => (
            <li key={emotion} className={emotion === top ? 'font-bold text-white' : ''}>
              <div className="mb-1 flex justify-between capitalize"><span>{emotion}</span><span>{probability.toFixed(2)}%</span></div>
              <div className="h-2.5 rounded-full bg-white/10">
                <motion.div className="h-full rounded-full" style={{ background: EMOTIONS[emotion].color }}
                  initial={{ width: 0 }} animate={{ width: `${probability}%` }} />
              </div>
            </li>
          ))}
        </ul>
        <div className="glass h-80 min-w-0 p-3" role="img" aria-label="Radar chart of the six emotion probabilities">
          <ResponsiveContainer width="100%" height="100%">
            <RadarChart data={probabilities} outerRadius="70%">
              <PolarGrid stroke="#ffffff22" />
              <PolarAngleAxis dataKey="emotion" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
              <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
              <Tooltip formatter={(v) => `${v}%`} contentStyle={{ background: '#0f1533', border: 0 }} />
              <Radar dataKey="probability" stroke={color} fill={color} fillOpacity={0.35} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </motion.div>
  )
}
