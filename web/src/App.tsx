import { useCallback, useEffect, useState } from "react";
import { ApiError, getHealth, getStats, listInspections } from "./api";
import { HistoryTable } from "./components/HistoryTable";
import { ReviewQueue } from "./components/ReviewQueue";
import { StatsPanel } from "./components/StatsPanel";
import { UploadCard } from "./components/UploadCard";
import type {
  HealthResponse,
  InspectionMode,
  InspectionRecord,
  StatsResponse,
} from "./types";

const PAGE_SIZE = 10;

export function App() {
  const [mode, setMode] = useState<InspectionMode>("sensitive");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiOfflineError, setApiOfflineError] = useState<string | null>(null);

  const [pending, setPending] = useState<InspectionRecord[]>([]);
  const [pendingLoading, setPendingLoading] = useState(true);
  const [pendingError, setPendingError] = useState<string | null>(null);

  const [history, setHistory] = useState<InspectionRecord[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [verdictFilter, setVerdictFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [page, setPage] = useState(0);

  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [statsError, setStatsError] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    setPendingLoading(true);
    setHistoryLoading(true);
    setStatsLoading(true);

    try {
      const h = await getHealth();
      setHealth(h);
      setApiOfflineError(null);
    } catch (err) {
      setHealth(null);
      setApiOfflineError(
        err instanceof ApiError ? err.message : "API is offline."
      );
    }

    await Promise.all([
      listInspections({ verdict: "flag", status: "pending", limit: 100 })
        .then((rows) => {
          setPending(rows);
          setPendingError(null);
        })
        .catch((err) => {
          setPendingError(
            err instanceof ApiError ? err.message : "Failed to load queue."
          );
        })
        .finally(() => setPendingLoading(false)),

      listInspections({
        verdict: verdictFilter || undefined,
        status: statusFilter || undefined,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      })
        .then((rows) => {
          setHistory(rows);
          setHistoryError(null);
        })
        .catch((err) => {
          setHistoryError(
            err instanceof ApiError ? err.message : "Failed to load history."
          );
        })
        .finally(() => setHistoryLoading(false)),

      getStats()
        .then((s) => {
          setStats(s);
          setStatsError(null);
        })
        .catch((err) => {
          setStatsError(
            err instanceof ApiError ? err.message : "Failed to load stats."
          );
        })
        .finally(() => setStatsLoading(false)),
    ]);
  }, [verdictFilter, statusFilter, page]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  return (
    <div className="container">
      <header className="topbar">
        <div>
          <h1>PCB Defect Inspection</h1>
          <p className="subtitle">
            PatchCore (wide_resnet50_2) —{" "}
            {health?.model_loaded ? "Model Ready" : "Checking API..."}
          </p>
        </div>
        <div className="mode-control">
          <label htmlFor="mode-select">Operating Mode:</label>
          <select
            id="mode-select"
            value={mode}
            onChange={(e) => setMode(e.target.value as InspectionMode)}
          >
            <option value="sensitive">sensitive (20:1 cost)</option>
            <option value="strict">strict (5% FAR)</option>
          </select>
        </div>
      </header>

      {apiOfflineError && <p className="error-banner">{apiOfflineError}</p>}

      <StatsPanel stats={stats} loading={statsLoading} error={statsError} />

      <UploadCard mode={mode} onInspected={() => void refreshAll()} />

      <ReviewQueue
        items={pending}
        loading={pendingLoading}
        error={pendingError}
        onReviewed={() => void refreshAll()}
      />

      <HistoryTable
        items={history}
        loading={historyLoading}
        error={historyError}
        verdictFilter={verdictFilter}
        statusFilter={statusFilter}
        page={page}
        pageSize={PAGE_SIZE}
        onVerdictChange={(v) => {
          setVerdictFilter(v);
          setPage(0);
        }}
        onStatusChange={(s) => {
          setStatusFilter(s);
          setPage(0);
        }}
        onPageChange={setPage}
      />
    </div>
  );
}

export default App;
