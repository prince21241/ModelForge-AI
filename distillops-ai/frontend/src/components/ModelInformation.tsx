import { Card, Notice, SoftPath } from "./ui";

type ModelInformationProps = {
  connected: boolean;
  modelLabel: string;
  checkpoint: string | null;
  studentLoaded: boolean | null;
};

const FACTS: { term: string; detail: string }[] = [
  { term: "Student", detail: "google/flan-t5-small" },
  { term: "Teacher", detail: "gpt-4o-mini" },
  { term: "Student training", detail: "72 examples, 30 epochs" },
  { term: "Frozen checkpoint", detail: "models/student/flan-t5-small-dated12/epoch-30" },
  { term: "Recorded locked test", detail: "Teacher 5/5 exact. Student 3/5 exact." },
];

export function ModelInformation({ connected, modelLabel, checkpoint, studentLoaded }: ModelInformationProps) {
  const loaded =
    studentLoaded === null ? "Not reported" : studentLoaded ? "Loaded in this API process" : "Not loaded yet";

  return (
    <div className="space-y-6">
      <Card>
        <p className="text-xs font-semibold uppercase tracking-wide text-blue-700">Recorded project</p>
        <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">Model information</h2>
        <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-600">
          These are the verified training and evaluation facts for this portfolio. They are not a production accuracy
          claim. The locked test is five synthetic prose memos.
        </p>
        <dl className="mt-5 grid gap-4 sm:grid-cols-2">
          {FACTS.map((fact) => (
            <div key={fact.term} className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3">
              <dt className="text-xs font-semibold uppercase tracking-wide text-slate-500">{fact.term}</dt>
              <dd className="mt-1 text-sm font-medium text-slate-900">
                {fact.detail.includes("models/") ? <SoftPath value={fact.detail} /> : fact.detail}
              </dd>
            </div>
          ))}
        </dl>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <h2 className="text-lg font-semibold text-slate-900">Teacher and student</h2>
          <p className="mt-3 text-sm leading-6 text-slate-600">
            The teacher is gpt-4o-mini. It writes structured JSON through the OpenAI API. The student is an
            encoder-decoder, google/flan-t5-small, fine-tuned to emit the same five fields. The student does not call
            the teacher at inference time.
          </p>
          <p className="mt-3 text-sm leading-6 text-slate-600">
            Of the 72 training targets, 20 were verified teacher labels and 52 were generated ground truth. The
            checkpoint was kept because it matched the training set. Validation score was not the selection rule.
          </p>
        </Card>
        <Card>
          <h2 className="text-lg font-semibold text-slate-900">Local inference</h2>
          <p className="mt-3 text-sm leading-6 text-slate-600">
            Student inference stays in the API process on this machine. A CUDA build of PyTorch uses a local GPU when
            one is available. The health check does not report CPU or GPU. There is no remote student endpoint.
          </p>
          <dl className="mt-4 space-y-3 text-sm">
            <div>
              <dt className="text-slate-500">API connection</dt>
              <dd className="font-medium text-slate-900">{connected ? "Connected" : "Unavailable"}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Reported model</dt>
              <dd className="break-all font-medium text-slate-900">{connected ? modelLabel : "Not reported"}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Reported checkpoint</dt>
              <dd className="font-medium text-slate-900">{checkpoint ? <SoftPath value={checkpoint} /> : "Not reported"}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Checkpoint load</dt>
              <dd className="font-medium text-slate-900">{loaded}</dd>
            </div>
          </dl>
        </Card>
      </div>

      <Card>
        <h2 className="text-lg font-semibold text-slate-900">Data and evaluation</h2>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6 text-slate-600">
          <li>The invoices are synthetic. They are not customer documents.</li>
          <li>Train, validation, and test use different layouts. Validation is account statements. The locked test is prose memos.</li>
          <li>The recorded test result is teacher 5/5 exact and student 3/5 exact. The student missed fields on two of the five invoices.</li>
          <li>Teacher validation was not completed for every invoice. This page does not fill in that missing score.</li>
          <li>Five invoices cannot support a production accuracy claim.</li>
        </ul>
      </Card>

      <Notice>
        The student is not production-validated. Review every extraction. The API does not return a calibrated
        confidence score.
      </Notice>
    </div>
  );
}
