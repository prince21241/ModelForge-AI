import { useState } from "react";
import { Loader2 } from "lucide-react";
import { SAMPLE_INVOICE_LABEL, SAMPLE_INVOICE_TEXT } from "../sampleInvoice";
import { isDocumentResult, METHOD_LABELS, type ExtractResponse, type InputMode, type InvoiceFields } from "../types";
import { InferenceDetails } from "./InferenceDetails";
import { ResultsPanel } from "./ResultsPanel";
import { UploadPanel } from "./UploadPanel";
import { Card, ErrorNote, TabButton } from "./ui";

type ExtractWorkspaceProps = {
  mode: InputMode;
  onMode: (mode: InputMode) => void;
  documentText: string;
  onDocumentText: (value: string) => void;
  file: File | null;
  onFile: (file: File | null, error?: string) => void;
  loading: boolean;
  error: string | null;
  result: ExtractResponse | null;
  edited: InvoiceFields;
  onEdit: (key: keyof InvoiceFields, value: string) => void;
  onExtract: () => void;
  onClear: () => void;
};

export function ExtractWorkspace({
  mode,
  onMode,
  documentText,
  onDocumentText,
  file,
  onFile,
  loading,
  error,
  result,
  edited,
  onEdit,
  onExtract,
  onClear,
}: ExtractWorkspaceProps) {
  const [copyMessage, setCopyMessage] = useState<string | null>(null);
  const documentResult = isDocumentResult(result) ? result : null;

  async function onCopy() {
    if (!result) {
      return;
    }
    const payload = {
      fields: edited,
      model_prediction: result.fields,
      model: result.model,
      latency_ms: result.latency_ms,
    };
    try {
      await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
      setCopyMessage("Copied JSON.");
    } catch {
      setCopyMessage("Copy failed in this browser.");
    }
  }

  return (
    <div className="grid min-w-0 gap-6 lg:grid-cols-2" data-testid="extract-workspace">
      <Card>
        <div className="flex flex-wrap gap-2" role="tablist" aria-label="Invoice input">
          <TabButton type="button" selected={mode === "text"} onClick={() => onMode("text")}>
            Paste invoice text
          </TabButton>
          <TabButton type="button" selected={mode === "upload"} onClick={() => onMode("upload")}>
            Upload invoice file
          </TabButton>
        </div>
        {mode === "text" ? (
          <div className="mt-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">Invoice text</h2>
                <p className="mt-1 text-sm text-slate-500">Paste one invoice. The student reads this text as written.</p>
              </div>
              <button
                type="button"
                onClick={() => onDocumentText(SAMPLE_INVOICE_TEXT)}
                className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
              >
                {SAMPLE_INVOICE_LABEL}
              </button>
            </div>
            <p className="mt-3 text-xs text-slate-500">
              The sample button only fills this box. Extraction still comes from the student API.
            </p>
            <textarea
              value={documentText}
              onChange={(event) => onDocumentText(event.target.value)}
              aria-label="Invoice text"
              className="mt-3 min-h-72 w-full rounded-xl border border-slate-300 p-3 text-sm leading-6 outline-none ring-blue-600 focus:ring-2"
              placeholder="Paste invoice text"
            />
          </div>
        ) : (
          <div className="mt-5">
            <h2 className="text-lg font-semibold text-slate-900">Invoice file</h2>
            <p className="mt-1 text-sm text-slate-500">
              The file stays in this browser. The server reads it once and does not keep the original.
            </p>
            <div className="mt-3">
              <UploadPanel file={file} onFile={onFile} />
            </div>
          </div>
        )}
        <div className="mt-4 flex flex-wrap gap-3">
          <button
            type="button"
            onClick={onExtract}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-wait disabled:bg-blue-400"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            {loading ? "Extracting fields" : "Extract Fields"}
          </button>
        </div>
        {loading ? (
          <p className="mt-3 text-sm text-blue-800" role="status">
            {mode === "upload"
              ? "Reading the document. OCR and the first model request can take longer."
              : "Running the student. The first request loads the checkpoint and can take longer."}
          </p>
        ) : null}
        {error ? (
          <div className="mt-3">
            <ErrorNote>{error}</ErrorNote>
          </div>
        ) : null}
        <div className="mt-6 border-t border-slate-100 pt-4">
          <h2 className="text-sm font-semibold text-slate-900">Document parsing</h2>
          {documentResult ? (
            <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2">
              <div>
                <dt className="text-slate-500">File</dt>
                <dd className="break-all font-medium text-slate-900">{documentResult.filename}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Pages</dt>
                <dd className="font-medium text-slate-900">{documentResult.page_count}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Parsing method</dt>
                <dd className="font-medium text-slate-900">{METHOD_LABELS[documentResult.extraction_method]}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Document latency</dt>
                <dd className="font-medium text-slate-900">{Math.round(documentResult.document_latency_ms)} ms</dd>
              </div>
              <div>
                <dt className="text-slate-500">Total request</dt>
                <dd className="font-medium text-slate-900">{Math.round(documentResult.total_latency_ms)} ms</dd>
              </div>
            </dl>
          ) : (
            <p className="mt-2 text-sm text-slate-500">
              {mode === "upload"
                ? "Parsing details appear after the file is read."
                : "This request sends the pasted text. There is no PDF or OCR step."}
            </p>
          )}
          {documentResult ? (
            <details className="mt-4">
              <summary className="cursor-pointer text-sm font-semibold text-slate-900">Extracted text</summary>
              <pre className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap text-sm leading-6 text-slate-700">
                {documentResult.extracted_text}
              </pre>
            </details>
          ) : null}
        </div>
      </Card>
      <div className="min-w-0 space-y-6">
        <ResultsPanel
          raw={result?.fields ?? null}
          edited={edited}
          onEdit={onEdit}
          onClear={onClear}
          onCopy={() => void onCopy()}
          copyDisabled={result === null}
          copyMessage={copyMessage}
        />
        <InferenceDetails result={result} />
      </div>
    </div>
  );
}
