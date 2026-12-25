import { useTheme } from '@/components/theme-provider';
import { Button } from '@/components/ui/button';
import { ThemeEnum } from '@/constants/common';
import { useCapabilitiesQuery } from '@/hooks/use-local-source';
import { useSidebarCollapse } from '@/layouts/components/app-sidebar/use-sidebar-collapse';
import { Routes } from '@/routes-base';
import {
  BookOpen,
  Bot,
  Cable,
  Cpu,
  Database,
  Layers,
  MessageSquare,
  Monitor,
  Moon,
  PanelLeft,
  Settings,
  User,
  Sun,
} from 'lucide-react';
import { Suspense, type PropsWithChildren } from 'react';
import { NavLink } from 'react-router';

const links = [
  [Routes.HarnessDemo, 'Chat', MessageSquare],
  [Routes.HarnessDemo + '/context', 'Next chat context', Layers],
  [Routes.HarnessDemo + '/memory', 'Memory Wiki', BookOpen],
  [Routes.Datasets, 'Knowledge bases', Database],
  [Routes.Integrations + Routes.Model, 'Models', Cpu],
  [Routes.Integrations + Routes.Mcp, 'MCP servers', Cable],
  [Routes.HarnessDemo + '/harnesses', 'Harnesses', Bot],
  [Routes.HarnessDemo + '/profile', 'Profile', User],
  [Routes.HarnessDemo + Routes.Preferences, 'Preferences', Settings],
] as const;

export function DesktopSidebar({
  status,
  needsInput,
}: {
  status: string;
  needsInput: boolean;
}) {
  const { collapsed, toggleCollapsed } = useSidebarCollapse();
  const { theme, setTheme } = useTheme();
  const label = collapsed ? 'hidden' : 'hidden md:block';
  return (
    <nav
      aria-label="Desktop"
      className={`flex min-h-0 w-14 flex-col gap-1 overflow-y-auto border-r border-border-default bg-bg-base p-2 text-sm text-text-primary ${collapsed ? '' : 'md:w-52'}`}
    >
      <div className="mb-3 flex min-h-10 items-center gap-2 px-2">
        <img src="/logo.svg" alt="RAGFlow" className="size-6 md:hidden" />
        <button
          onClick={toggleCollapsed}
          className="hidden size-6 items-center justify-center md:flex"
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          <PanelLeft size={17} />
        </button>
        <strong className={label}>RAGFlow Desktop</strong>
      </div>
      {links.map(([to, name, Icon]) => (
        <NavLink
          key={to}
          to={to}
          end={to === Routes.HarnessDemo}
          aria-label={name}
          title={name}
          className="flex min-h-10 items-center gap-3 rounded-lg px-3 text-text-secondary hover:bg-bg-card aria-[current=page]:bg-bg-card aria-[current=page]:font-medium aria-[current=page]:text-text-primary"
        >
          <Icon size={16} className="shrink-0" />
          <span className={label}>{name}</span>
          {needsInput && to === Routes.HarnessDemo && (
            <span
              role="status"
              aria-label="Chat needs input"
              className="size-2 shrink-0 rounded-full bg-accent-primary"
            />
          )}
        </NavLink>
      ))}
      <div className="mt-auto pt-5">
        <p className={label + ' px-3 pb-3 text-xs text-text-secondary'}>
          {status}
        </p>
        <div
          role="group"
          aria-label="Appearance"
          className="flex flex-wrap justify-center gap-1 rounded-lg bg-bg-card p-1"
        >
          {(
            [
              [ThemeEnum.Light, Sun],
              [ThemeEnum.Dark, Moon],
              [ThemeEnum.System, Monitor],
            ] as const
          ).map(([value, Icon]) => (
            <button
              key={value}
              className="flex h-8 min-w-8 flex-1 items-center justify-center rounded-md text-text-secondary aria-pressed:bg-bg-component aria-pressed:text-text-primary"
              title={value + ' theme'}
              aria-pressed={theme === value}
              onClick={() => setTheme(value)}
            >
              <Icon size={16} />
            </button>
          ))}
        </div>
      </div>
    </nav>
  );
}

function LocalWorkspace({ children }: PropsWithChildren) {
  const { data, isLoading, refetch } = useCapabilitiesQuery();
  if (isLoading)
    return (
      <p role="status" className="p-6">
        Connecting to Desktop…
      </p>
    );
  if (!data?.desktop)
    return (
      <div className="space-y-4 p-6">
        <h2 className="text-lg font-semibold">Desktop service unavailable</h2>
        <p>Start the Desktop engine to use this page. Your chat stays open.</p>
        <Button onClick={() => void refetch()}>Retry</Button>
      </div>
    );
  return (
    <Suspense
      fallback={
        <p role="status" className="p-6">
          Loading…
        </p>
      }
    >
      {children}
    </Suspense>
  );
}

export function ProductWorkspace({ children }: PropsWithChildren) {
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(window.location.hostname)) {
    return (
      <p className="p-6">
        Open this page on the desktop using localhost. Paired devices can use
        Chat.
      </p>
    );
  }
  return <LocalWorkspace>{children}</LocalWorkspace>;
}
