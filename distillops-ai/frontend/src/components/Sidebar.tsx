import { BarChart3, Cpu, FileSearch, GitCompare, LayoutDashboard, Network } from "lucide-react";
import { PAGE_TITLES, type ViewId } from "../types";

const ITEMS: { id: ViewId; icon: typeof LayoutDashboard }[] = [
  { id: "dashboard", icon: LayoutDashboard },
  { id: "extract", icon: FileSearch },
  { id: "comparison", icon: GitCompare },
  { id: "benchmarks", icon: BarChart3 },
  { id: "model", icon: Cpu },
  { id: "architecture", icon: Network },
];

type SidebarProps = {
  view: ViewId;
  onChange: (view: ViewId) => void;
};

export function Sidebar({ view, onChange }: SidebarProps) {
  return (
    <aside className="min-w-0 max-w-full border-b border-white/10 bg-navy text-slate-100 md:min-h-screen md:border-b-0 md:border-r">
      <div className="px-5 py-5">
        <p className="text-lg font-semibold tracking-tight">DistillOps AI</p>
        <p className="mt-1 text-xs text-slate-300">Invoice extraction portfolio</p>
      </div>
      <nav
        className="flex min-w-0 max-w-full gap-2 overflow-x-auto px-3 pb-4 md:block md:space-y-1 md:overflow-visible md:px-3"
        aria-label="Primary"
      >
        {ITEMS.map((item) => {
          const Icon = item.icon;
          const active = view === item.id;
          const label = PAGE_TITLES[item.id];
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onChange(item.id)}
              className={`flex min-w-max items-center gap-2 whitespace-nowrap rounded-lg border-l-2 px-3 py-2 text-left text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-300 md:w-full ${
                active ? "border-blue-400 bg-white/15 text-white" : "border-transparent text-slate-300 hover:bg-white/10 hover:text-white"
              }`}
              aria-current={active ? "page" : undefined}
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{label}</span>
            </button>
          );
        })}
      </nav>
      <p className="px-5 pb-5 text-xs leading-5 text-slate-400">Local review tool. Not a production system.</p>
    </aside>
  );
}
