import type { StatsResponse } from "../types";

interface Props {
  stats: StatsResponse | null;
  loading: boolean;
  error: string | null;
}

export function StatsPanel({ stats, loading, error }: Props) {
  return (
    <section className="card">
      <h2>Inspection Stats</h2>
      {error && <p className="error-banner">{error}</p>}
      {loading && !stats && <p className="muted">Loading stats...</p>}
      {stats && (
        <div className="stats-grid">
          <div className="stat-box">
            <span className="stat-label">Total</span>
            <strong className="stat-value">{stats.total}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">Flagged</span>
            <strong className="stat-value">{stats.flagged}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">Pending Reviews</span>
            <strong className="stat-value">{stats.pending_reviews}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">Confirmed Defects</span>
            <strong className="stat-value">{stats.confirmed_defects}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">False Alarms</span>
            <strong className="stat-value">{stats.false_alarms}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">Confirmed FA Rate</span>
            <strong className="stat-value">
              {(stats.confirmed_false_alarm_rate * 100).toFixed(1)}%
            </strong>
          </div>
        </div>
      )}
    </section>
  );
}
