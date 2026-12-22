import type { InspectionRecord } from "../types";

interface Props {
  items: InspectionRecord[];
  loading: boolean;
  error: string | null;
  verdictFilter: string;
  statusFilter: string;
  page: number;
  pageSize: number;
  onVerdictChange: (val: string) => void;
  onStatusChange: (val: string) => void;
  onPageChange: (nextPage: number) => void;
}

export function HistoryTable({
  items,
  loading,
  error,
  verdictFilter,
  statusFilter,
  page,
  pageSize,
  onVerdictChange,
  onStatusChange,
  onPageChange,
}: Props) {
  return (
    <section className="card">
      <div className="section-head">
        <h2>Inspection History</h2>
        <div className="filters">
          <label>
            Verdict:
            <select
              value={verdictFilter}
              onChange={(e) => onVerdictChange(e.target.value)}
            >
              <option value="">All</option>
              <option value="pass">pass</option>
              <option value="flag">flag</option>
            </select>
          </label>
          <label>
            Review Status:
            <select
              value={statusFilter}
              onChange={(e) => onStatusChange(e.target.value)}
            >
              <option value="">All</option>
              <option value="pending">pending</option>
              <option value="confirmed_defect">confirmed_defect</option>
              <option value="false_alarm">false_alarm</option>
              <option value="not_required">not_required</option>
            </select>
          </label>
        </div>
      </div>

      {error && <p className="error-banner">{error}</p>}
      {loading && <p className="muted">Loading history...</p>}
      {!loading && !error && items.length === 0 && (
        <p className="muted">No inspections match the selected filters.</p>
      )}

      {items.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Filename</th>
                <th>Mode</th>
                <th>Score</th>
                <th>Verdict</th>
                <th>Review Status</th>
                <th>Note</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {items.map((row) => (
                <tr key={row.id}>
                  <td>#{row.id}</td>
                  <td>{row.filename}</td>
                  <td>{row.mode}</td>
                  <td>{row.raw_score.toFixed(4)}</td>
                  <td>
                    <span
                      className={`badge ${
                        row.verdict === "pass" ? "badge-pass" : "badge-flag"
                      }`}
                    >
                      {row.verdict}
                    </span>
                  </td>
                  <td>{row.review_status}</td>
                  <td>{row.reviewer_note ?? "—"}</td>
                  <td>{row.latency_ms.toFixed(0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="pagination">
        <button
          type="button"
          disabled={page === 0 || loading}
          onClick={() => onPageChange(page - 1)}
        >
          Previous
        </button>
        <span>Page {page + 1}</span>
        <button
          type="button"
          disabled={items.length < pageSize || loading}
          onClick={() => onPageChange(page + 1)}
        >
          Next
        </button>
      </div>
    </section>
  );
}
