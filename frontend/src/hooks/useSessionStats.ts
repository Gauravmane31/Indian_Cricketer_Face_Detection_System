import { useCallback, useState } from 'react'
import type { DecisionState } from '../types/api'

export type SessionEntry = {
  id: string
  source: 'single' | 'batch'
  timestamp: string
  outcome: DecisionState | 'error'
  faceCount: number
  durationMs: number
}

export type SessionStats = {
  processed: number
  accepted: number
  uncertain: number
  rejected: number
  errors: number
  totalLatencyMs: number
  recent: SessionEntry[]
}

const INITIAL_STATS: SessionStats = {
  processed: 0,
  accepted: 0,
  uncertain: 0,
  rejected: 0,
  errors: 0,
  totalLatencyMs: 0,
  recent: [],
}

/**
 * Tracks strictly ephemeral, in-memory counts for the current browser tab.
 * Never stores uploaded images, filenames, or personal data.
 */
export function useSessionStats() {
  const [stats, setStats] = useState<SessionStats>(INITIAL_STATS)

  const recordOutcome = useCallback(
    (entry: Omit<SessionEntry, 'id' | 'timestamp'>) => {
      setStats(prev => {
        const nextEntry: SessionEntry = {
          ...entry,
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          timestamp: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
        }
        return {
          processed: prev.processed + 1,
          accepted: prev.accepted + (entry.outcome === 'accepted' ? 1 : 0),
          uncertain: prev.uncertain + (entry.outcome === 'uncertain' ? 1 : 0),
          rejected: prev.rejected + (entry.outcome === 'unknown' ? 1 : 0),
          errors: prev.errors + (entry.outcome === 'error' ? 1 : 0),
          totalLatencyMs: prev.totalLatencyMs + entry.durationMs,
          recent: [nextEntry, ...prev.recent].slice(0, 8),
        }
      })
    },
    [],
  )

  const resetSession = useCallback(() => setStats(INITIAL_STATS), [])

  return { stats, recordOutcome, resetSession }
}
