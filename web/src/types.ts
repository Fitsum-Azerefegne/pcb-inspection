export type InspectionMode = "sensitive" | "strict";
export type Verdict = "pass" | "flag";
export type ReviewStatus =
  | "pending"
  | "confirmed_defect"
  | "false_alarm"
  | "not_required";
export type ReviewDecision = "confirmed_defect" | "false_alarm";

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  default_mode: InspectionMode;
  thresholds: Record<InspectionMode, number>;
}

export interface PredictResponse {
  id: number;
  raw_score: number;
  verdict: Verdict;
  threshold: number;
  mode: InspectionMode;
  latency_ms: number;
  heatmap_png_base64: string;
}

export interface InspectionRecord {
  id: number;
  created_at: string;
  filename: string;
  image_path: string;
  raw_score: number;
  verdict: Verdict;
  mode: InspectionMode;
  threshold: number;
  latency_ms: number;
  heatmap_path: string;
  review_status: ReviewStatus;
  reviewer_note: string | null;
  reviewed_at: string | null;
}

export interface StatsResponse {
  total: number;
  flagged: number;
  pending_reviews: number;
  confirmed_defects: number;
  false_alarms: number;
  confirmed_false_alarm_rate: number;
}
