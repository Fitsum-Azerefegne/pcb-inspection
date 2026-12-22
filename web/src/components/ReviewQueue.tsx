import { useState } from "react";
import {
  ApiError,
  inspectionHeatmapUrl,
  inspectionImageUrl,
  reviewInspection,
} from "../api";
import type { InspectionRecord, ReviewDecision } from "../types";

interface Props {
  items: InspectionRecord[];
  loading: boolean;
  error: string | null;
  onReviewed: () => void;
}

export function ReviewQueue({ items, loading, error, onReviewed }: Props) {
  const [notes, setNotes] = useState<Record<number, string>>({});
  const [submittingId, setSubmittingId] = useState<number | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  async function handleReview(id: number, decision: ReviewDecision) {
    setSubmittingId(id);
    setActionError(null);
    try {
      await reviewInspection(id, decision, notes[id]);
      onReviewed();
    } catch (err) {
      if (err instanceof ApiError) {
        setActionError(`Inspection #${id} (${err.status}): ${err.message}`);
      } else {
        setActionError(`Inspection #${id}: Review failed.`);
      }
    } finally {
      setSubmittingId(null);
    }
  }

  return (
    <section className="card">
      <h2>Pending Review Queue ({items.length})</h2>
      {error && <p className="error-banner">{error}</p>}
      {actionError && <p className="error-banner">{actionError}</p>}
      {loading && <p className="muted">Loading pending reviews...</p>}
      {!loading && !error && items.length === 0 && (
        <p className="muted">No flagged inspections waiting for review.</p>
      )}

      <div className="queue-list">
        {items.map((item) => {
          const busy = submittingId === item.id;
          return (
            <div key={item.id} className="queue-item">
              <div className="queue-header">
                <strong>
                  #{item.id} — {item.filename}
                </strong>
                <span>
                  Score: <strong>{item.raw_score.toFixed(4)}</strong> (thresh{" "}
                  {item.threshold.toFixed(2)}, {item.mode})
                </span>
              </div>
              <div className="image-pair">
                <figure>
                  <img src={inspectionImageUrl(item.id)} alt={item.filename} />
                  <figcaption>Photo</figcaption>
                </figure>
                <figure>
                  <img
                    src={inspectionHeatmapUrl(item.id)}
                    alt={`${item.filename} heatmap`}
                  />
                  <figcaption>Heatmap</figcaption>
                </figure>
              </div>
              <div className="queue-actions">
                <input
                  type="text"
                  placeholder="Optional reviewer note..."
                  value={notes[item.id] ?? ""}
                  onChange={(e) =>
                    setNotes((prev) => ({ ...prev, [item.id]: e.target.value }))
                  }
                  disabled={busy}
                />
                <button
                  type="button"
                  className="btn-danger"
                  disabled={busy}
                  onClick={() => handleReview(item.id, "confirmed_defect")}
                >
                  Confirmed defect
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={busy}
                  onClick={() => handleReview(item.id, "false_alarm")}
                >
                  False alarm
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
