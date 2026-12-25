import { memo, type ReactNode } from 'react';
import Markdown from 'react-markdown';
import {
  CheckCircle2,
  CircleAlert,
  LoaderCircle,
  Shield,
  Terminal,
} from 'lucide-react';
import { MarkdownRemarkPluginsLite } from '@/constants/markdown-remark-plugins';
import markdownStyles from '@/components/markdown-content/index.module.less';
import { NativeRequest, type NativeRequestEvent } from './native-request';
import type { AgentTool, ProviderName } from './saved-chats';

export type ChatRowEvent = NativeRequestEvent & {
  type: string;
  text?: string;
  error?: string | { message?: string };
  reason?: string;
  status?: string;
  title?: string;
  tool?: string;
  exitCode?: number;
  durationMs?: number;
  decisions?: { status: string; outcome?: string }[];
  agentId?: string;
  parentAgentId?: string;
  parentToolId?: string;
  name?: string;
  description?: string;
  activity?: string;
  output?: string;
  tools?: AgentTool[];
};

const ProviderInitials: Record<ProviderName, string> = {
  codex: 'CX',
  codebuddy: 'CB',
  dsh: 'DS',
  claude: 'CL',
};

const ToolLabels: Record<string, string> = {
  commandExecution: 'Command',
  fileChange: 'File changes',
  mcpToolCall: 'MCP tool',
  dynamicToolCall: 'Tool',
  webSearch: 'Web search',
  collabAgentToolCall: 'Agent',
  'item/commandExecution/requestApproval': 'Command',
  'item/fileChange/requestApproval': 'File changes',
  'item/permissions/requestApproval': 'Access',
};

const StatusLabels: Record<string, string> = {
  in_progress: 'Running',
  inProgress: 'Running',
  running: 'Running',
  pending: 'Pending',
  idle: 'Idle',
  unknown: 'Unknown',
  stopped: 'Stopped',
  disconnected: 'Disconnected',
  completed: 'Completed',
  failed: 'Failed',
  approved: 'Allowed',
  rejected: 'Declined',
  declined: 'Declined',
  cancelled: 'Cancelled',
  interrupted: 'Interrupted',
  unconfirmed: 'Result unconfirmed',
};

const MarkdownComponents = {
  img: ({ alt }: { alt?: string }) => <span>{alt || '[Image omitted]'}</span>,
  a: ({ href, children }: { href?: string; children?: ReactNode }) => (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
};

function eventText(event: ChatRowEvent) {
  if (typeof event.error === 'string') return event.error;
  return (
    event.error?.message ||
    event.text ||
    event.tool ||
    event.title ||
    event.reason ||
    event.status ||
    ''
  );
}

export default memo(function ChatRow({
  event,
  selectedProvider,
  respond,
}: {
  event: ChatRowEvent;
  selectedProvider: ProviderName;
  respond: (path: string, body: object) => Promise<void>;
}) {
  if (
    event.type === 'approval_request' ||
    event.type === 'user_input_request'
  ) {
    return <NativeRequest event={event} respond={respond} />;
  }
  if (event.type === 'assistant_message') {
    return (
      <div className="msg">
        <div className="msg-avatar tone-blue" aria-hidden="true">
          {ProviderInitials[selectedProvider]}
        </div>
        <div className="msg-content break-words">
          <div
            className={`${markdownStyles.markdownContentWrapper} overflow-x-auto [&_pre]:overflow-x-auto`}
            dir="auto"
          >
            <Markdown
              remarkPlugins={MarkdownRemarkPluginsLite}
              components={MarkdownComponents}
              skipHtml
            >
              {event.text ?? ''}
            </Markdown>
          </div>
          {event.status && <small>Partial reply · {event.status}</small>}
        </div>
      </div>
    );
  }
  if (event.type === 'user_message') {
    return (
      <div className="msg msg-user">
        <div className="bubble-user whitespace-pre-wrap break-words">
          {eventText(event)}
          {event.status && <div>Incomplete turn · {event.status}</div>}
          {event.decisions?.map(({ status, outcome }, index) => (
            <div key={index}>
              Permission · {StatusLabels[status] ?? status}
              {outcome && ' · Tool ' + (StatusLabels[outcome] ?? outcome)}
            </div>
          ))}
        </div>
      </div>
    );
  }
  if (event.type === 'agent_update') {
    const status = event.status || 'unknown';
    const active = ['running', 'pending', 'in_progress', 'inProgress'].includes(
      status,
    );
    const Icon = active
      ? LoaderCircle
      : status === 'completed'
        ? CheckCircle2
        : CircleAlert;
    return (
      <details className="min-w-0 rounded-xl border border-border-default bg-bg-card text-sm">
        <summary className="cursor-pointer break-words px-3 py-2 text-text-primary">
          <Icon
            size={15}
            aria-hidden="true"
            className={`mx-1 inline-block ${active ? 'animate-spin' : ''}`}
          />
          <strong>{event.name || 'Subagent'}</strong>
          <span className="ml-2 text-text-secondary">
            {StatusLabels[status] ?? status}
          </span>
          {active && event.activity && (
            <span className="ml-2 text-xs text-text-secondary">
              {event.activity}
            </span>
          )}
          {!!event.tools?.length && (
            <span className="ml-2 text-xs text-text-secondary">
              {event.tools.length} tool{' '}
              {event.tools.length === 1 ? 'call' : 'calls'}
            </span>
          )}
        </summary>
        <div className="space-y-2 break-words border-t border-border-default px-3 py-2 text-text-secondary">
          {event.description && <p dir="auto">{event.description}</p>}
          {!!event.tools?.length && (
            <ol>
              {event.tools.map((tool) => (
                <li key={tool.id} className="flex justify-between gap-3 py-1">
                  <span className="min-w-0">
                    {ToolLabels[tool.name] || tool.name || 'Tool'}
                  </span>
                  <span>{StatusLabels[tool.status] ?? tool.status}</span>
                </li>
              ))}
            </ol>
          )}
          {event.output ? (
            <div>
              <div className="text-xs">Latest reply</div>
              <p
                dir="auto"
                className="max-h-64 overflow-auto whitespace-pre-wrap text-text-primary"
              >
                {event.output}
              </p>
            </div>
          ) : (
            <p>
              {active
                ? 'Waiting for the agent’s reply…'
                : 'No separate reply was recorded.'}
            </p>
          )}
        </div>
      </details>
    );
  }
  if (event.error) {
    return (
      <div className="view-sub flex items-start gap-2 break-words" role="alert">
        <CircleAlert size={16} className="mt-0.5 shrink-0" aria-hidden="true" />
        <span className="min-w-0">{eventText(event)}</span>
      </div>
    );
  }
  if (event.type === 'turn_completed') {
    if (['completed', 'end_turn'].includes(event.status ?? '')) return null;
    return (
      <div
        className="break-words text-sm text-text-secondary"
        role={event.status === 'failed' ? 'alert' : 'status'}
      >
        {event.status === 'failed'
          ? 'The harness could not finish this turn.'
          : `Turn ended · ${event.status ?? 'unknown'}`}
      </div>
    );
  }
  if (['started', 'ready', 'turn_started'].includes(event.type)) return null;

  const permission = event.type === 'request_resolved';
  const running = ['running', 'pending', 'in_progress', 'inProgress'].includes(
    event.status ?? '',
  );
  const failed = event.status === 'failed';
  const Icon = permission
    ? Shield
    : running
      ? LoaderCircle
      : failed
        ? CircleAlert
        : event.status === 'completed'
          ? CheckCircle2
          : Terminal;
  const tool = event.tool || event.type.replaceAll('_', ' ');
  const label = ToolLabels[tool] ?? tool;
  const status = event.status
    ? (StatusLabels[event.status] ?? event.status)
    : !event.tool
      ? eventText(event)
      : '';
  const exitCode = Number.isSafeInteger(event.exitCode)
    ? event.exitCode
    : undefined;
  const durationMs =
    typeof event.durationMs === 'number' &&
    Number.isFinite(event.durationMs) &&
    event.durationMs >= 0
      ? event.durationMs
      : undefined;

  return (
    <div
      className={`border-b border-border-default py-2 text-sm${event.agentId ? ' ml-4' : ''}`}
    >
      <div className="flex min-w-0 items-start gap-2">
        <Icon
          size={15}
          className={`mt-0.5 shrink-0 text-text-secondary${running ? ' animate-spin' : ''}`}
          aria-hidden="true"
        />
        <span className="min-w-0 flex-1 break-words text-text-primary">
          {permission ? 'Permission' : label}
          {permission && label !== 'Request' && ` · ${label}`}
        </span>
        <span className="max-w-[50%] break-words text-text-secondary">
          {status}
        </span>
      </div>
      {(exitCode !== undefined || durationMs !== undefined) && (
        <dl className="mt-1 flex flex-wrap gap-x-4 gap-y-1 pl-6 text-xs text-text-secondary">
          {exitCode !== undefined && (
            <div className="flex gap-1">
              <dt>Exit code</dt>
              <dd>{exitCode}</dd>
            </div>
          )}
          {durationMs !== undefined && (
            <div className="flex gap-1">
              <dt>Duration</dt>
              <dd>
                {durationMs < 1000
                  ? `${Math.round(durationMs)} ms`
                  : `${(durationMs / 1000).toFixed(1)} s`}
              </dd>
            </div>
          )}
        </dl>
      )}
    </div>
  );
});
