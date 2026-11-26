import { lazy, Suspense } from "react";
import type { ComparisonPoint, SinglePoint } from "../benchmarkMetrics";

const ComparisonPlot = lazy(() => import("./ChartPlots").then((module) => ({ default: module.ComparisonPlot })));
const SinglePlot = lazy(() => import("./ChartPlots").then((module) => ({ default: module.SinglePlot })));

function PlotFallback({ testId, label, tall }: { testId: string; label: string; tall?: boolean }) {
  return (
    <div className="mt-4 max-w-full overflow-x-auto" data-testid={testId} role="img" aria-label={label}>
      <div className={`${tall ? "h-72" : "mt-3 h-56"} w-full min-w-[20rem] animate-pulse rounded-xl bg-slate-100`} />
    </div>
  );
}

function hasPairValue(data: ComparisonPoint[]): boolean {
  return data.some((point) => point.teacher !== null || point.student !== null);
}

function hasSingleValue(data: SinglePoint[]): boolean {
  return data.some((point) => point.value !== null);
}

function PairTable({ data, testId }: { data: ComparisonPoint[]; testId: string }) {
  return (
    <div className="mt-4 max-w-full overflow-x-auto">
      <table className="w-full min-w-[20rem] text-left text-sm" data-testid={testId}>
        <thead className="text-slate-500">
          <tr>
            <th className="py-2 pr-3 font-medium" scope="col">
              Measure
            </th>
            <th className="py-2 pr-3 font-medium text-blue-700" scope="col">
              Teacher
            </th>
            <th className="py-2 font-medium text-teal-700" scope="col">
              Student
            </th>
          </tr>
        </thead>
        <tbody>
          {data.map((point) => (
            <tr key={point.key} className="border-t border-slate-100">
              <th className="py-2 pr-3 font-medium text-slate-800" scope="row">
                {point.label}
              </th>
              <td className="py-2 pr-3 text-slate-700">{point.teacherLabel}</td>
              <td className="py-2 text-slate-700">{point.studentLabel}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ComparisonChart({
  title,
  description,
  data,
  unit,
  testId,
  domain,
}: {
  title: string;
  description: string;
  data: ComparisonPoint[];
  unit: string;
  testId: string;
  domain?: [number, number | "auto"];
}) {
  const plotted = data.map((point) => ({
    label: point.label,
    Teacher: point.teacher,
    Student: point.student,
  }));
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <h3 className="text-base font-semibold text-slate-900">{title}</h3>
      <p className="mt-1 text-sm leading-6 text-slate-600">{description}</p>
      {data.length === 0 || !hasPairValue(data) ? (
        <p className="mt-4 text-sm text-slate-600">Not available</p>
      ) : (
        <Suspense fallback={<PlotFallback testId={testId} label={title} tall />}>
          <ComparisonPlot title={title} plotted={plotted} unit={unit} testId={testId} domain={domain} />
        </Suspense>
      )}
      {data.length > 0 ? <PairTable data={data} testId={`${testId}-data`} /> : null}
    </section>
  );
}

function SingleTable({ data, testId, heading }: { data: SinglePoint[]; testId: string; heading: string }) {
  return (
    <table className="mt-4 w-full text-left text-sm" data-testid={testId}>
      <thead className="text-slate-500">
        <tr>
          <th className="py-2 pr-3 font-medium" scope="col">
            {heading}
          </th>
          <th className="py-2 font-medium" scope="col">
            Value
          </th>
        </tr>
      </thead>
      <tbody>
        {data.map((point) => (
          <tr key={point.key} className="border-t border-slate-100">
            <th className="py-2 pr-3 font-medium text-slate-800" scope="row">
              {point.label}
            </th>
            <td className="py-2 text-slate-700">{point.text}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function SingleChart({
  title,
  data,
  unit,
  testId,
  color,
  domain,
}: {
  title: string;
  data: SinglePoint[];
  unit: string;
  testId: string;
  color: string;
  domain?: [number, number | "auto"];
}) {
  const plotted = data.map((point) => ({ label: point.label, Value: point.value }));
  return (
    <div>
      <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
      {data.length === 0 || !hasSingleValue(data) ? (
        <p className="mt-3 text-sm text-slate-600">Not available</p>
      ) : (
        <Suspense fallback={<PlotFallback testId={testId} label={title} />}>
          <SinglePlot title={title} plotted={plotted} unit={unit} testId={testId} color={color} domain={domain} />
        </Suspense>
      )}
      {data.length > 0 ? <SingleTable data={data} testId={`${testId}-data`} heading="Measure" /> : null}
    </div>
  );
}
