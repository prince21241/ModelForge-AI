import { FileSearch, GitCompare } from "lucide-react";
import { exactMatchDetail, exactMatchRate, fieldComparison, lockedTestLabel, percentText } from "../benchmarkMetrics";
import { testReport, useBenchmarks } from "../useBenchmarks";
import type { ViewId } from "../types";
import { ComparisonChart } from "./BenchmarkCharts";
import { Card, ErrorNote, LoadingBlock, Notice, SecondaryButton } from "./ui";

type OverviewDashboardProps = {
  modelLabel: string;
  studentLoaded: boolean | null;
  onNavigate: (view: ViewId) => void;
};

export function OverviewDashboard({ modelLabel, studentLoaded, onNavigate }: OverviewDashboardProps) {
  const { library, error } = useBenchmarks();
  const teacher = testReport(library, "teacher");
  const student = testReport(library, "student");
  const ready = teacher && student ? { teacher, student } : null;
  const sample = ready ? lockedTestLabel([ready.teacher, ready.student]) : "Locked test: Not available";
  const loadedLabel =
    studentLoaded === null ? "Load state was not reported." : studentLoaded ? "Loaded in this API process." : "Loads on the first extraction.";

  return (
    <div className="space-y-6">
      <Card>
        <p className="text-xs font-semibold uppercase tracking-wide text-blue-700">DistillOps AI</p>
        <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">Invoice extraction portfolio</h2>
        <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-600">
          A local student model extracts vendor, invoice number, date, total, and currency from one invoice at a time.
          The teacher is gpt-4o-mini. The student is a fine-tuned FLAN-T5-small checkpoint. Review every result. Saved
          scores come from the Phase 4 reports already on this machine.
        </p>
      </Card>

      {error ? <ErrorNote>{error}</ErrorNote> : null}
      {library === null && error === null ? <LoadingBlock label="Loading saved benchmark reports." /> : null}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Active student</h3>
          <p className="mt-3 break-words text-lg font-semibold text-slate-900">{modelLabel}</p>
          <p className="mt-2 text-sm text-slate-600">{loadedLabel}</p>
        </Card>
        {library || error ? (
          <>
        <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm md:p-6" data-testid="overview-teacher-exact">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Teacher exact match</h3>
          <p className="mt-3 text-3xl font-semibold tracking-tight text-blue-700">
            {ready ? percentText(exactMatchRate(ready.teacher)) : "Not available"}
          </p>
          <p className="mt-2 text-sm text-slate-600">{ready ? exactMatchDetail(ready.teacher) : "Saved test report"}</p>
        </article>
        <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm md:p-6" data-testid="overview-student-exact">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Student exact match</h3>
          <p className="mt-3 text-3xl font-semibold tracking-tight text-teal-700">
            {ready ? percentText(exactMatchRate(ready.student)) : "Not available"}
          </p>
          <p className="mt-2 text-sm text-slate-600">{ready ? exactMatchDetail(ready.student) : "Saved test report"}</p>
        </article>
        <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm md:p-6" data-testid="overview-sample-size">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Benchmark sample</h3>
          <p className="mt-3 text-lg font-semibold text-slate-900">{sample}</p>
          <p className="mt-2 text-sm text-slate-600">Synthetic invoices. End-to-end accuracy is shown only when the saved report includes it.</p>
        </article>
          </>
        ) : null}
      </div>

      {library && !ready ? (
        <Card>
          <p className="text-sm text-slate-600">The completed test reports are not both available on this machine.</p>
        </Card>
      ) : null}

      {ready ? (
        <ComparisonChart
          title="Locked-test field accuracy"
          description="Share of scored fields that match the expected value in the saved Phase 4 test reports. Opening this page does not rescore those invoices."
          data={fieldComparison(ready.teacher, ready.student)}
          unit="%"
          testId="overview-field-accuracy"
          domain={[0, 100]}
        />
      ) : null}

      <div className="flex flex-wrap gap-3">
        <SecondaryButton type="button" onClick={() => onNavigate("extract")}>
          <FileSearch className="h-4 w-4" aria-hidden="true" />
          Open extraction
        </SecondaryButton>
        <SecondaryButton type="button" onClick={() => onNavigate("comparison")}>
          <GitCompare className="h-4 w-4" aria-hidden="true" />
          Open comparison
        </SecondaryButton>
      </div>

      <Notice>
        This sample is too small for reliable production accuracy claims. The student is not production-validated, and
        the response has no calibrated confidence score. OCR and the student can misread text.
      </Notice>
    </div>
  );
}
