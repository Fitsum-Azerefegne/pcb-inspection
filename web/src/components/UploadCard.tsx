import { useEffect, useState } from "react";
import { ApiError, predictImage } from "../api";
import type { InspectionMode, PredictResponse } from "../types";

interface Props {
  mode: InspectionMode;
  onInspected: () => void;
}

export function UploadCard({ mode, onInspected }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predictImage(file, mode);
      setResult(res);
      onInspected();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Unexpected upload error."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="card">
      <h2>Inspect PCB Image</h2>
      <form className="upload-form" onSubmit={handleSubmit}>
        <input
          type="file"
          accept="image/*"
          onChange={(e) => {
            setFile(e.target.files?.[0] ?? null);
            setResult(null);
            setError(null);
          }}
        />
        <button type="submit" disabled={!file || loading}>
          {loading ? "Inspecting..." : `Run Inspection (${mode})`}
        </button>
      </form>

      {error && <p className="error-banner">{error}</p>}

      {result && (
        <div className="result-box">
          <div className="result-meta">
            <span
              className={`badge ${
                result.verdict === "pass" ? "badge-pass" : "badge-flag"
              }`}
            >
              {result.verdict.toUpperCase()}
            </span>
            <span>
              Raw Score: <strong>{result.raw_score.toFixed(4)}</strong>
            </span>
            <span>
              Threshold ({result.mode}):{" "}
              <strong>{result.threshold.toFixed(4)}</strong>
            </span>
            <span>
              Latency: <strong>{result.latency_ms.toFixed(1)} ms</strong>
            </span>
          </div>
          <div className="image-pair">
            {previewUrl && (
              <figure>
                <img src={previewUrl} alt="Original PCB" />
                <figcaption>Original</figcaption>
              </figure>
            )}
            <figure>
              <img
                src={`data:image/png;base64,${result.heatmap_png_base64}`}
                alt="Anomaly Heatmap Overlay"
              />
              <figcaption>Heatmap Overlay</figcaption>
            </figure>
          </div>
        </div>
      )}
    </section>
  );
}
