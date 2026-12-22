import type {
  HealthResponse,
  InspectionMode,
  InspectionRecord,
  PredictResponse,
  ReviewDecision,
  StatsResponse,
} from "./types";

const BASE_URL = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(`${BASE_URL}${path}`, init);
  } catch {
    throw new ApiError(
      0,
      `Cannot reach API at ${BASE_URL}. Make sure the FastAPI server is running.`
    );
  }

  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const body = (await resp.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(resp.status, detail);
  }

  return (await resp.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function predictImage(
  file: File,
  mode: InspectionMode
): Promise<PredictResponse> {
  const form = new FormData();
  form.append("file", file);
  return request<PredictResponse>(
    `/predict?mode=${encodeURIComponent(mode)}`,
    { method: "POST", body: form }
  );
}

export function listInspections(params: {
  status?: string;
  verdict?: string;
  limit?: number;
  offset?: number;
}): Promise<InspectionRecord[]> {
  const qs = new URLSearchParams();
  if (params.status) qs.set("status", params.status);
  if (params.verdict) qs.set("verdict", params.verdict);
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  if (params.offset !== undefined) qs.set("offset", String(params.offset));
  const query = qs.toString();
  return request<InspectionRecord[]>(
    `/inspections${query ? `?${query}` : ""}`
  );
}

export function reviewInspection(
  id: number,
  decision: ReviewDecision,
  note?: string
): Promise<InspectionRecord> {
  return request<InspectionRecord>(`/inspections/${id}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decision, note: note?.trim() || null }),
  });
}

export function getStats(): Promise<StatsResponse> {
  return request<StatsResponse>("/stats");
}

export function inspectionImageUrl(id: number): string {
  return `${BASE_URL}/inspections/${id}/image`;
}

export function inspectionHeatmapUrl(id: number): string {
  return `${BASE_URL}/inspections/${id}/heatmap`;
}
