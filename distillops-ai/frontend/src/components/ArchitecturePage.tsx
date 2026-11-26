import { Card } from "./ui";

const STEPS: { title: string; detail: string }[] = [
  {
    title: "Document upload",
    detail: "Paste text, or choose a PDF, PNG, or JPEG. The file stays in the browser until you send the request.",
  },
  {
    title: "PDF parsing / OCR",
    detail: "A text PDF is read locally. A scanned page or image is read with local Tesseract. Text is not sent to an external OCR service.",
  },
  {
    title: "FastAPI backend",
    detail: "The local API checks the file type, size, and text length. It rejects oversized input instead of truncating it.",
  },
  {
    title: "Student inference",
    detail: "The frozen FLAN-T5-small checkpoint runs in this API process. Decoding is greedy, with one beam and a 512-token source limit.",
  },
  {
    title: "Structured JSON",
    detail: "The response contains vendor, invoice number, date, total, and currency. Empty fields stay empty.",
  },
  {
    title: "Human review",
    detail: "Every response asks for review. Edits stay in the browser. The original model prediction remains visible.",
  },
];

export function ArchitecturePage() {
  return (
    <div className="space-y-6">
      <Card>
        <p className="text-xs font-semibold uppercase tracking-wide text-blue-700">Local pipeline</p>
        <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">System architecture</h2>
        <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-600">
          Extraction stays on this workstation. The teacher is a separate branch and runs only after you confirm a
          request.
        </p>
      </Card>

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_20rem]">
        <Card>
          <ol className="space-y-0" data-testid="architecture-flow">
            {STEPS.map((step, index) => (
              <li key={step.title} className="relative pl-8">
                {index < STEPS.length - 1 ? (
                  <span className="absolute bottom-0 left-[0.4rem] top-6 w-px bg-slate-200" aria-hidden="true" />
                ) : null}
                <span className="absolute left-0 top-1.5 h-3.5 w-3.5 rounded-full border-2 border-blue-700 bg-white" aria-hidden="true" />
                <h3 className="text-base font-semibold text-slate-900">{step.title}</h3>
                <p className="mt-1 pb-6 text-sm leading-6 text-slate-600">{step.detail}</p>
              </li>
            ))}
          </ol>
        </Card>

        <aside className="rounded-2xl border border-dashed border-amber-300 bg-amber-50 p-5 shadow-sm" aria-label="Consent-gated teacher branch">
          <p className="text-xs font-semibold uppercase tracking-wide text-amber-800">Optional branch</p>
          <h2 className="mt-2 text-lg font-semibold text-slate-900">Teacher comparison</h2>
          <p className="mt-3 text-sm leading-6 text-slate-700">
            This branch is off unless the backend enables it. Opening the comparison screen does not call OpenAI. A
            live call starts only after you confirm, and that confirmation is consent to send the invoice text to
            gpt-4o-mini.
          </p>
          <p className="mt-3 text-sm leading-6 text-slate-700">
            Both models then read the same text. A field difference is model disagreement. It is not a scored error,
            because a pasted invoice has no ground-truth labels.
          </p>
        </aside>
      </div>
    </div>
  );
}
