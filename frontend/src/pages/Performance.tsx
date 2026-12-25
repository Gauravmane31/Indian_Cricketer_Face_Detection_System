import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../services/api'

type ClassMetrics = {
  precision: number
  recall: number
  'f1-score': number
  support: number
}

type WilsonInterval = {
  point: number | null
  lower: number | null
  upper: number | null
  k: number
  n: number
}

type ExtendedEval = {
  confidence_intervals_wilson_95?: Record<string, Record<string, WilsonInterval>>
  statistical_reliability_note?: string
  model_artifact_sizes_bytes?: Record<string, number | null>
  split_leakage_audit?: {
    total_split_images: number
    leakage_checks_passed: boolean
    details: {
      exact_cross_partition_duplicates: number
      cross_partition_near_duplicate_groups: number
      source_group_cross_partition_overlaps?: number
      unknown_identity_overlap: string[]
    }
  }
  human_review_summary?: {
    total_known_crops: number
    status_counts: Record<string, number>
    all_verified: boolean
  }
  baseline_comparison?: Record<string, {
    validation_accuracy: number | null
    validation_macro_f1: number | null
    test_accuracy: number | null
    test_macro_f1: number | null
    rejection_threshold: number | null
    known_acceptance_rate: number | null
    unknown_rejection_rate: number | null
    false_acceptance_rate: number | null
    validation_ece: number | null
    validation_brier: number | null
  }>
}

type Analytics = {
  selected_backend?: string
  metrics: Record<string, number>
  per_class: Record<string, ClassMetrics>
  confusion_matrix?: number[][]
  confusion_matrix_labels?: string[]
  extended?: ExtendedEval | null
}

function formatName(key: string): string {
  return key.replaceAll('_', ' ').replace(/\b\w/g, char => char.toUpperCase())
}

function formatPct(value: number | null | undefined): string {
  return typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : '—'
}

function formatCi(ci?: WilsonInterval): string {
  if (!ci || ci.lower === null || ci.upper === null) return '—'
  return `${(ci.lower * 100).toFixed(1)}%–${(ci.upper * 100).toFixed(1)}% (n=${ci.n})`
}

function PageHeader({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return (
    <div className="page-header">
      <div className="eyebrow">{eyebrow}</div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  )
}

function Card({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return <section className={`card ${className}`}>{children}</section>
}

type GenderEval = {
  equity_warning: string
  groups: Record<string, {
    registered_players: number
    players_with_images: number
    trained_in_v1_model: number
    total_raw_images: number
    evaluation_v1: {
      evaluated: boolean
      known_test_images: number
      top1_accuracy: WilsonInterval | null
      unknown_rejection_rate: WilsonInterval | null
      note: string
    }
  }>
  architecture_scale_benchmark?: {
    warning: string
    results: {
      identities: number
      prototype: { fit_ms: number; incremental_add_ms: number; query_median_like_mean_ms: number; storage_bytes: number }
      cosine_nn: { fit_ms: number; query_mean_ms: number; raw_embedding_bytes: number }
      linear_svm_platt: { fit_ms: number; query_mean_ms: number; storage_bytes: number }
    }[]
  } | null
}

export default function Performance() {
  const [analytics, setAnalytics] = useState<Analytics | null>(null)
  const [genderEval, setGenderEval] = useState<GenderEval | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    api.get<Analytics>('/api/analytics')
      .then(response => setAnalytics(response.data))
      .catch(() => setError('Evaluation report unavailable.'))
    api.get<GenderEval>('/api/evaluation/gender')
      .then(response => setGenderEval(response.data))
      .catch(() => {})
  }, [])

  const metrics = analytics?.metrics ?? {}
  const perClass = Object.entries(analytics?.per_class ?? {})
    .filter(([key]) => ['virat_kohli', 'rohit_sharma', 'jasprit_bumrah', 'shubman_gill', 'hardik_pandya'].includes(key))
  const chartData = perClass.map(([key, value]) => ({
    name: formatName(key),
    value: Number(value['f1-score']) * 100,
    support: value.support,
  }))
  const ext = analytics?.extended
  const facenetCi = ext?.confidence_intervals_wilson_95?.facenet_svm
  const matrix = analytics?.confusion_matrix ?? []
  const labels = analytics?.confusion_matrix_labels ?? []
  const comparison = ext?.baseline_comparison

  return (
    <>
      <PageHeader
        eyebrow="Evaluation"
        title="Model performance"
        description="Actual held-out and open-set rejection results with Wilson 95% confidence intervals and explicit sample denominators."
      />
      {error && <div className="error-banner" role="alert">{error}</div>}
      <div className="notice warning" role="note">
        <div>
          <strong>Exploratory academic results only</strong>
          <p>
            {ext?.statistical_reliability_note ?? 'The known-person test set has 13 images (2–3 per player). Unknowns are other cricketers from the source dataset, not a general population.'}
          </p>
        </div>
      </div>

      <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          ['Test accuracy', metrics.accuracy, `n=${metrics.test_image_count ?? '—'}`, facenetCi?.known_test_accuracy],
          ['Balanced accuracy', metrics.balanced_accuracy, `n=${metrics.test_image_count ?? '—'}`, undefined],
          ['Top-2 accuracy', metrics.top_2_accuracy, `n=${metrics.test_image_count ?? '—'}`, undefined],
          ['Macro F1', metrics.f1_macro, '5 classes', undefined],
          ['Unknown rejection', metrics.unknown_rejection_rate, `${metrics.unknown_rejected_count ?? '—'}/${metrics.unknown_test_images ?? '—'}`, facenetCi?.unknown_rejection_rate],
          ['False acceptance (FAR)', metrics.false_acceptance_rate, `${metrics.unknown_false_acceptance_count ?? '—'}/${metrics.unknown_test_images ?? '—'}`, facenetCi?.unknown_false_acceptance_rate],
          ['Known false rejection', metrics.known_player_false_rejection_rate, `${metrics.known_player_false_rejection_count ?? '—'}/${metrics.test_image_count ?? '—'}`, facenetCi?.known_false_rejection_rate],
          ['Overall coverage', metrics.overall_coverage, `${metrics.overall_coverage_count ?? '—'}/${metrics.overall_sample_count ?? '—'}`, facenetCi?.overall_coverage],
        ].map(([label, value, denom, ci]) => (
          <Card key={String(label)}>
            <div className="flex items-center justify-between gap-2">
              <span className="metric-label">{String(label)}</span>
              <span className="text-[10px] text-[var(--muted)]">{String(denom)}</span>
            </div>
            <div className="mt-2 text-2xl font-semibold">
              {typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : '—'}
            </div>
            {ci && (
              <div className="mt-1 text-[11px] text-[var(--muted)]">
                95% CI: {formatCi(ci as WilsonInterval)}
              </div>
            )}
          </Card>
        ))}
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-[1fr_340px]">
        <Card>
          <div className="section-heading">
            <div>
              <div className="metric-label">Known test set (n={metrics.test_image_count ?? 13})</div>
              <h2 className="mt-1">Per-class F1 score (%)</h2>
            </div>
          </div>
          <div className="mt-5 h-[280px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: 'var(--muted)' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: 'var(--muted)' }} />
                <Tooltip formatter={(val) => [`${Number(val).toFixed(1)}%`, 'F1 score']} />
                <Bar dataKey="value" fill="#2563eb" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <div className="metric-label">Governance & leakage audit</div>
          <div className="mt-4 space-y-3 text-sm">
            <div className="flex justify-between border-b border-[var(--border)] pb-2">
              <span className="text-[var(--muted)]">Rejection threshold</span>
              <strong>{typeof metrics.rejection_threshold === 'number' ? metrics.rejection_threshold.toFixed(5) : '—'}</strong>
            </div>
            <div className="flex justify-between border-b border-[var(--border)] pb-2">
              <span className="text-[var(--muted)]">Split leakage check</span>
              <span className={ext?.split_leakage_audit?.leakage_checks_passed ? 'pill success' : 'pill warning'}>
                {ext?.split_leakage_audit?.leakage_checks_passed ? 'Passed (0 overlaps)' : 'Unavailable'}
              </span>
            </div>
            <div className="flex justify-between border-b border-[var(--border)] pb-2">
              <span className="text-[var(--muted)]">Human label review</span>
              <span className="pill warning">
                {ext?.human_review_summary
                  ? `${ext.human_review_summary.status_counts.Pending ?? 0}/${ext.human_review_summary.total_known_crops} Pending`
                  : 'Pending'}
              </span>
            </div>
            <div className="flex justify-between border-b border-[var(--border)] pb-2">
              <span className="text-[var(--muted)]">Accuracy when accepted</span>
              <strong>{formatPct(metrics.accuracy_among_accepted)} ({metrics.correct_accepted_known_count ?? '—'}/{metrics.overall_coverage_count ?? '—'})</strong>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">SVM artifact size</span>
              <strong>{ext?.model_artifact_sizes_bytes?.['face_embedding_svm.joblib'] ? `${(ext.model_artifact_sizes_bytes['face_embedding_svm.joblib'] / 1024).toFixed(1)} KB` : '—'}</strong>
            </div>
          </div>
        </Card>
      </div>

      {comparison && (
        <Card className="mt-4">
          <div className="section-heading">
            <div>
              <div className="metric-label">Model comparison</div>
              <h2 className="mt-1">FaceNet + Linear SVM vs. MobileNetV2 baseline</h2>
            </div>
            <span className="pill success">Selected: {analytics?.selected_backend ?? 'facenet_svm'}</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Val Acc (n=13)</th>
                  <th>Test Acc (n=13)</th>
                  <th>Test Macro F1</th>
                  <th>Threshold</th>
                  <th>Known Acc.</th>
                  <th>Unk. Rej. (n=81)</th>
                  <th>Val ECE</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(comparison).map(([backend, row]) => (
                  <tr key={backend}>
                    <td className="font-medium">{backend === 'facenet_svm' ? 'FaceNet 512-D + Linear SVM' : 'MobileNetV2 (Baseline)'}</td>
                    <td>{formatPct(row.validation_accuracy)}</td>
                    <td>{formatPct(row.test_accuracy)}</td>
                    <td>{formatPct(row.test_macro_f1)}</td>
                    <td>{typeof row.rejection_threshold === 'number' ? row.rejection_threshold.toFixed(4) : '—'}</td>
                    <td>{formatPct(row.known_acceptance_rate)}</td>
                    <td>{formatPct(row.unknown_rejection_rate)}</td>
                    <td>{typeof row.validation_ece === 'number' ? row.validation_ece.toFixed(4) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {matrix.length > 0 && labels.length === matrix.length && (
        <Card className="mt-4">
          <div className="section-heading">
            <div>
              <div className="metric-label">Known held-out test set</div>
              <h2 className="mt-1">Confusion matrix (actual rows × predicted columns)</h2>
            </div>
            <span className="pill">n = {metrics.test_image_count ?? 13}</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Actual \ Predicted</th>
                  {labels.map(label => <th key={label} className="text-center">{formatName(label).split(' ')[0]}</th>)}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, rowIdx) => (
                  <tr key={labels[rowIdx]}>
                    <td className="font-medium">{formatName(labels[rowIdx])}</td>
                    {row.map((val, colIdx) => (
                      <td key={colIdx} className={`cm-cell ${rowIdx === colIdx && val > 0 ? 'cm-diag' : ''}`}>
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <Card className="mt-4">
        <div className="section-heading">
          <div>
            <div className="metric-label">Per-class metrics</div>
            <h2 className="mt-1">Held-out classification report</h2>
          </div>
          <span className="pill">n = {metrics.test_image_count ?? 13}</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Player</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
            </thead>
            <tbody>
              {perClass.map(([key, value]) => (
                <tr key={key}>
                  <td>{formatName(key)}</td>
                  <td>{(value.precision * 100).toFixed(1)}%</td>
                  <td>{(value.recall * 100).toFixed(1)}%</td>
                  <td>{(value['f1-score'] * 100).toFixed(1)}%</td>
                  <td>{value.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {genderEval && (
        <Card className="mt-4">
          <div className="section-heading">
            <div>
              <div className="metric-label">Gender-aware evaluation</div>
              <h2 className="mt-1">Men&apos;s vs. Women&apos;s cricket representation &amp; metrics</h2>
            </div>
            <span className="pill warning">Gender NOT a model feature</span>
          </div>
          <div className="notice warning" role="note">
            <div><strong>Representation gap disclosure</strong><p>{genderEval.equity_warning}</p></div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Group</th><th>Registered</th><th>With Images</th><th>Trained (v1)</th><th>Raw Images</th><th>Test Acc (95% CI)</th><th>Unknown Rej.</th></tr>
              </thead>
              <tbody>
                {(['men', 'women'] as const).map(g => {
                  const row = genderEval.groups[g]
                  if (!row) return null
                  return (
                    <tr key={g}>
                      <td className="font-medium capitalize">{g}&apos;s Cricket</td>
                      <td>{row.registered_players}</td>
                      <td>{row.players_with_images}</td>
                      <td>{row.trained_in_v1_model}</td>
                      <td>{row.total_raw_images.toLocaleString()}</td>
                      <td>{row.evaluation_v1.evaluated && row.evaluation_v1.top1_accuracy ? `${formatPct(row.evaluation_v1.top1_accuracy.point)} (${formatCi(row.evaluation_v1.top1_accuracy)})` : 'Not yet evaluated'}</td>
                      <td>{row.evaluation_v1.evaluated && row.evaluation_v1.unknown_rejection_rate ? formatPct(row.evaluation_v1.unknown_rejection_rate.point) : 'Not yet evaluated'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {genderEval?.architecture_scale_benchmark && (
        <Card className="mt-4">
          <div className="section-heading">
            <div>
              <div className="metric-label">Synthetic system benchmark (compute &amp; storage only)</div>
              <h2 className="mt-1">Scalability: Linear SVM vs. Cosine-NN vs. Prototype Cosine</h2>
            </div>
          </div>
          <p className="mt-2 text-xs text-[var(--muted)]">{genderEval.architecture_scale_benchmark.warning}</p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Identities</th><th>SVM Fit</th><th>Proto Fit</th><th>Proto Inc. Add</th><th>SVM Query</th><th>Proto Query</th><th>SVM Size</th><th>Proto Size</th></tr>
              </thead>
              <tbody>
                {genderEval.architecture_scale_benchmark.results.map(r => (
                  <tr key={r.identities}>
                    <td className="font-medium">{r.identities}</td>
                    <td>{r.linear_svm_platt.fit_ms.toFixed(1)} ms</td>
                    <td>{r.prototype.fit_ms.toFixed(1)} ms</td>
                    <td>{r.prototype.incremental_add_ms.toFixed(3)} ms</td>
                    <td>{r.linear_svm_platt.query_mean_ms.toFixed(3)} ms</td>
                    <td>{r.prototype.query_median_like_mean_ms.toFixed(3)} ms</td>
                    <td>{(r.linear_svm_platt.storage_bytes / 1024).toFixed(0)} KB</td>
                    <td>{(r.prototype.storage_bytes / 1024).toFixed(1)} KB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  )
}
