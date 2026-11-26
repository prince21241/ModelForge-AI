type TopBarProps = {
  title: string;
  connected: boolean;
  modelLabel: string;
};

export function TopBar({ title, connected, modelLabel }: TopBarProps) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-4 md:px-8">
      <div className="min-w-0">
        <p className="text-xs font-medium uppercase tracking-wide text-blue-700">DistillOps AI</p>
        <h1 className="truncate text-xl font-semibold tracking-tight text-slate-900">{title}</h1>
      </div>
      <div className="flex max-w-full flex-wrap items-center gap-3 text-sm">
        <span className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          <span className={`h-2 w-2 rounded-full ${connected ? "bg-teal-500" : "bg-rose-500"}`} aria-hidden="true" />
          <span>{connected ? "Backend connected" : "Backend unavailable"}</span>
        </span>
        <span className="max-w-full break-all rounded-full border border-blue-100 bg-blue-50 px-3 py-1 text-blue-800">
          Active model: {modelLabel}
        </span>
      </div>
    </header>
  );
}
