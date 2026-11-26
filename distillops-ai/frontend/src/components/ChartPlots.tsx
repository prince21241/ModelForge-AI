import { useEffect, useRef, useState, type ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from "recharts";

const TEACHER_COLOR = "#2563EB";
const STUDENT_COLOR = "#0D9488";

function useChartSize(fallback: { width: number; height: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState(fallback);

  useEffect(() => {
    const node = ref.current;
    if (!node) {
      return;
    }
    const measure = () => {
      const width = node.clientWidth;
      const height = node.clientHeight;
      if (width > 0 && height > 0) {
        setSize({ width, height });
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  return { ref, size };
}

function ChartFrame({
  testId,
  label,
  heightClass,
  fallback,
  children,
}: {
  testId: string;
  label: string;
  heightClass: string;
  fallback: { width: number; height: number };
  children: (size: { width: number; height: number }) => ReactNode;
}) {
  const { ref, size } = useChartSize(fallback);
  return (
    <div className="mt-4 max-w-full overflow-x-auto" data-testid={testId}>
      <div ref={ref} className={`${heightClass} w-full min-w-[20rem]`} role="img" aria-label={label}>
        {children(size)}
      </div>
    </div>
  );
}

type ChartTooltipProps = {
  active?: boolean;
  payload?: Array<{ name?: string; value?: number | string | null; color?: string }>;
  label?: string;
  unit?: string;
};

export function ChartTooltip({ active, payload, label, unit = "" }: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3 py-2 shadow-lg">
      <p className="text-xs font-semibold text-slate-900">{label}</p>
      <ul className="mt-1 space-y-1">
        {payload.map((item) => (
          <li key={String(item.name)} className="text-xs" style={{ color: item.color }}>
            {item.name}: {item.value === undefined || item.value === null ? "Not available" : `${item.value}${unit}`}
          </li>
        ))}
      </ul>
    </div>
  );
}

type Row = Record<string, string | number | null>;

export function ComparisonPlot({
  title,
  plotted,
  unit,
  testId,
  domain,
}: {
  title: string;
  plotted: Row[];
  unit: string;
  testId: string;
  domain?: [number, number | "auto"];
}) {
  return (
    <ChartFrame testId={testId} label={title} heightClass="h-72" fallback={{ width: 640, height: 288 }}>
      {(size) => (
        <BarChart width={size.width} height={size.height} data={plotted} barGap={6} barCategoryGap="28%">
          <CartesianGrid stroke="#e2e8f0" vertical={false} />
          <XAxis dataKey="label" tick={{ fill: "#475569", fontSize: 12 }} interval={0} />
          <YAxis domain={domain ?? [0, "auto"]} tick={{ fill: "#64748b", fontSize: 12 }} width={48} allowDecimals={false} />
          <Tooltip cursor={{ fill: "rgba(15, 23, 42, 0.04)" }} content={<ChartTooltip unit={unit} />} />
          <Legend />
          <Bar dataKey="Teacher" fill={TEACHER_COLOR} radius={[4, 4, 0, 0]} maxBarSize={42} />
          <Bar dataKey="Student" fill={STUDENT_COLOR} radius={[4, 4, 0, 0]} maxBarSize={42} />
        </BarChart>
      )}
    </ChartFrame>
  );
}

export function SinglePlot({
  title,
  plotted,
  unit,
  testId,
  color,
  domain,
}: {
  title: string;
  plotted: Row[];
  unit: string;
  testId: string;
  color: string;
  domain?: [number, number | "auto"];
}) {
  return (
    <ChartFrame testId={testId} label={title} heightClass="mt-3 h-56" fallback={{ width: 480, height: 224 }}>
      {(size) => (
        <BarChart width={size.width} height={size.height} data={plotted} barCategoryGap="30%">
          <CartesianGrid stroke="#e2e8f0" vertical={false} />
          <XAxis dataKey="label" tick={{ fill: "#475569", fontSize: 12 }} interval={0} />
          <YAxis domain={domain ?? [0, "auto"]} tick={{ fill: "#64748b", fontSize: 12 }} width={44} allowDecimals={false} />
          <Tooltip cursor={{ fill: "rgba(15, 23, 42, 0.04)" }} content={<ChartTooltip unit={unit} />} />
          <Bar dataKey="Value" name={title} fill={color} radius={[4, 4, 0, 0]} maxBarSize={42} />
        </BarChart>
      )}
    </ChartFrame>
  );
}
