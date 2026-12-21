import { motion } from 'framer-motion'
import { EMOTIONS } from '../emotions'

export default function Hero({ active }) {
  return (
    <section className="grid items-center gap-10 py-14 md:grid-cols-[1.4fr_1fr]">
      <div>
        <h1 className="text-4xl font-bold leading-tight sm:text-6xl">Understand the Emotion Behind Every Word.</h1>
        <p className="mt-5 max-w-xl text-lg text-slate-400">An intelligent emotion classification platform powered by Bidirectional GRU deep learning.</p>
        <a href="#detect" className="btn mt-8 bg-gradient-to-r from-violet-600 to-blue-600 text-white">Try it with your own words</a>
      </div>
      <div className="relative mx-auto size-72" aria-hidden="true">
        <motion.div className="absolute inset-16 rounded-full blur-2xl"
          animate={{ backgroundColor: EMOTIONS[active]?.color ?? '#6d28d9', scale: [1, 1.12, 1] }}
          transition={{ scale: { duration: 5, repeat: Infinity }, backgroundColor: { duration: 0.8 } }} />
        <div className="absolute inset-7 rounded-full border border-white/10" />
        {Object.entries(EMOTIONS).map(([name, { color, Icon }], i) => (
          <div key={name} className="absolute grid size-14 place-items-center rounded-full border border-white/10 bg-white/5 backdrop-blur transition-all duration-500"
            style={{ left: `${50 + 40 * Math.sin((i * Math.PI) / 3)}%`, top: `${50 - 40 * Math.cos((i * Math.PI) / 3)}%`,
              translate: '-50% -50%', color, scale: active === name ? 1.3 : 1, borderColor: active === name ? color : undefined }}>
            <Icon />
          </div>
        ))}
      </div>
    </section>
  )
}
