import { useEffect, useState } from "react";
import { ApiRequestError, extractDocument, extractInvoice, fetchHealth, fetchModels } from "./api";
import { ArchitecturePage } from "./components/ArchitecturePage";
import { BenchmarkView, ComparisonView } from "./components/BenchmarkScreens";
import { ExtractWorkspace } from "./components/ExtractWorkspace";
import { ModelInformation } from "./components/ModelInformation";
import { OverviewDashboard } from "./components/OverviewDashboard";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { EMPTY_FIELDS, PAGE_TITLES, type ExtractResponse, type InputMode, type InvoiceFields, type ViewId } from "./types";

export default function App() {
  const [view, setView] = useState<ViewId>("dashboard");
  const [connected, setConnected] = useState(false);
  const [modelLabel, setModelLabel] = useState("student");
  const [checkpoint, setCheckpoint] = useState<string | null>(null);
  const [studentLoaded, setStudentLoaded] = useState<boolean | null>(null);
  const [mode, setMode] = useState<InputMode>("text");
  const [documentText, setDocumentText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExtractResponse | null>(null);
  const [edited, setEdited] = useState<InvoiceFields>(EMPTY_FIELDS);

  useEffect(() => {
    let cancelled = false;
    async function loadStatus() {
      try {
        const [health, models] = await Promise.all([fetchHealth(), fetchModels()]);
        if (cancelled) {
          return;
        }
        setConnected(health.status === "ok");
        setCheckpoint(health.student_checkpoint);
        setStudentLoaded(health.student_loaded);
        const student = models.models.find((model) => model.name === "student");
        setModelLabel(student ? `${student.name} · ${student.identifier}` : "student");
      } catch {
        if (!cancelled) {
          setConnected(false);
          setCheckpoint(null);
          setStudentLoaded(null);
          setModelLabel("student");
        }
      }
    }
    void loadStatus();
    return () => {
      cancelled = true;
    };
  }, [result]);

  function editField(key: keyof InvoiceFields, value: string) {
    setEdited((current) => ({ ...current, [key]: value }));
  }

  function onFile(next: File | null, problem?: string) {
    setFile(next);
    setError(problem ?? null);
  }

  async function onExtract() {
    if (mode === "upload") {
      if (!file) {
        setError("Choose an invoice file before extracting.");
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const next = await extractDocument(file);
        setResult(next);
        setEdited({ ...next.fields });
      } catch (caught) {
        const message = caught instanceof ApiRequestError ? caught.message : "Backend unavailable.";
        setError(message);
      } finally {
        setLoading(false);
      }
      return;
    }
    if (!documentText.trim()) {
      setError("Enter invoice text before extracting.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const next = await extractInvoice(documentText);
      setResult(next);
      setEdited({ ...next.fields });
    } catch (caught) {
      const message = caught instanceof ApiRequestError ? caught.message : "Backend unavailable.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }

  function onClear() {
    setDocumentText("");
    setFile(null);
    setResult(null);
    setEdited(EMPTY_FIELDS);
    setError(null);
  }

  return (
    <div className="min-h-screen min-w-0 overflow-x-hidden bg-canvas text-slate-900 md:grid md:grid-cols-[17rem_1fr]">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-30 focus:rounded-lg focus:bg-white focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <Sidebar view={view} onChange={setView} />
      <div className="min-w-0">
        <TopBar title={PAGE_TITLES[view]} connected={connected} modelLabel={modelLabel} />
        <main id="main" className="min-w-0 p-4 md:p-8">
          {view === "dashboard" ? (
            <OverviewDashboard modelLabel={modelLabel} studentLoaded={studentLoaded} onNavigate={setView} />
          ) : null}
          {view === "extract" ? (
            <ExtractWorkspace
              mode={mode}
              onMode={setMode}
              documentText={documentText}
              onDocumentText={setDocumentText}
              file={file}
              onFile={onFile}
              loading={loading}
              error={error}
              result={result}
              edited={edited}
              onEdit={editField}
              onExtract={() => void onExtract()}
              onClear={onClear}
            />
          ) : null}
          {view === "model" ? (
            <ModelInformation
              connected={connected}
              modelLabel={modelLabel}
              checkpoint={checkpoint}
              studentLoaded={studentLoaded}
            />
          ) : null}
          {view === "architecture" ? <ArchitecturePage /> : null}
          {view === "comparison" ? <ComparisonView /> : null}
          {view === "benchmarks" ? <BenchmarkView /> : null}
        </main>
      </div>
    </div>
  );
}
