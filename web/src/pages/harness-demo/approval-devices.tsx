import { useCallback, useEffect, useRef, useState } from 'react';
import dayjs from 'dayjs';
import { ShieldCheck, ShieldOff } from 'lucide-react';
import { SelectWithSearch } from '@/components/originui/select-with-search';
import { Button } from '@/components/ui/button';
import { NativeRequest, type NativeRequestEvent } from './native-request';

type BridgeRequest = <T>(path: string, init?: RequestInit) => Promise<T>;
type ApprovalDevice = { id: string; address: string; expires: number };
type Grant = { deviceId: string; expires: number };
type DelegatedApproval = {
  requestId: string;
  provider: string;
  event: NativeRequestEvent & { expiresAt: number };
};

export function ApprovalDelegation({
  sessionId,
  devices,
  request,
}: {
  sessionId: string;
  devices: ApprovalDevice[];
  request: BridgeRequest;
}) {
  const [grant, setGrant] = useState<Grant>({ deviceId: '', expires: 0 });
  const [selected, setSelected] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const changes = useRef(0);
  const route = `/v1/sessions/${sessionId}/approval-device`;

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      const version = changes.current;
      try {
        const activeGrant = await request<Grant>(route, {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        if (version === changes.current) {
          setGrant(activeGrant);
          setError('');
        }
      } catch (cause) {
        if (controller.signal.aborted) return;
        if (version === changes.current) {
          setError(
            cause instanceof Error
              ? cause.message
              : 'Could not refresh approval devices',
          );
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 5000);
    }
    setGrant({ deviceId: '', expires: 0 });
    setSelected('');
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [request, route]);

  async function update(deviceId: string) {
    changes.current++;
    setBusy(true);
    setError('');
    try {
      const next = await request<Grant>(route, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ deviceId }),
      });
      setGrant(next);
      setSelected('');
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : 'Could not change the approval device',
      );
    } finally {
      changes.current++;
      setBusy(false);
    }
  }

  function delegate() {
    void update(selected);
  }
  function revoke() {
    void update('');
  }
  const active = grant.expires > Date.now() && grant.deviceId;
  const target = devices.find((device) => device.id === grant.deviceId);
  const choices = devices
    .filter((device) => device.expires > Date.now())
    .map((device) => ({
      value: device.id,
      label: `${device.address} · ${device.id.slice(-8)} · expires ${dayjs(device.expires).format('HH:mm')}`,
    }));

  return (
    <section className="min-w-0 space-y-2" aria-label="Remote approvals">
      <h3 className="text-sm font-medium">Remote approvals</h3>
      <p className="text-xs">
        Share this live chat’s permission requests, including proposed changes
        and arguments. Verify the pairing ID first.
      </p>
      {active ? (
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="min-w-0 break-all text-sm" role="status">
            {target?.address ?? 'Paired device'} · {grant.deviceId.slice(-8)} ·
            until {dayjs(grant.expires).format('HH:mm')}
          </span>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={busy}
            onClick={revoke}
          >
            <ShieldOff className="mr-1 size-4" />
            Revoke
          </Button>
        </div>
      ) : (
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <SelectWithSearch
            value={selected}
            options={choices}
            onChange={setSelected}
            disabled={busy}
            placeholder="Select paired device"
            emptyData="No paired remote devices"
            triggerClassName="min-w-0 max-w-full"
          />
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={busy || !selected}
            onClick={delegate}
          >
            <ShieldCheck className="mr-1 size-4" />
            Delegate this chat
          </Button>
        </div>
      )}
      {error && (
        <p role="alert" className="break-words text-sm">
          {error}
        </p>
      )}
    </section>
  );
}

function DelegatedRequest({
  approval,
  request,
  refresh,
}: {
  approval: DelegatedApproval;
  request: BridgeRequest;
  refresh: () => void;
}) {
  const respond = useCallback(
    async (path: string, body: object) => {
      if (path !== 'approval')
        throw new Error('Only approvals can be delegated');
      try {
        await request('/v1/approval-inbox/' + approval.requestId, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
      } finally {
        refresh();
      }
    },
    [approval.requestId, request, refresh],
  );
  return (
    <article className="min-w-0 space-y-2">
      <p className="break-words text-sm">
        {approval.provider} · expires{' '}
        {dayjs(approval.event.expiresAt).format('HH:mm')}
      </p>
      <NativeRequest event={approval.event} respond={respond} />
    </article>
  );
}

export function ApprovalInbox({ request }: { request: BridgeRequest }) {
  const [approvals, setApprovals] = useState<DelegatedApproval[]>([]);
  const [error, setError] = useState('');
  const [version, setVersion] = useState(0);
  function refresh() {
    setVersion((value) => value + 1);
  }
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const result = await request<{ approvals: DelegatedApproval[] }>(
          '/v1/approval-inbox',
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;
        setApprovals(result.approvals);
        setError('');
      } catch (cause) {
        if (controller.signal.aborted) return;
        setApprovals([]);
        setError(
          cause instanceof Error
            ? cause.message
            : 'Could not refresh remote approvals',
        );
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 3000);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [request, version]);
  const visible = approvals.filter(
    (approval) => approval.event.expiresAt > Date.now(),
  );
  if (!visible.length && !error) return null;
  return (
    <section
      className="fixed right-4 top-4 z-50 max-h-[80vh] w-[min(90vw,36rem)] space-y-3 overflow-auto rounded-xl border bg-bg-base p-4 shadow-lg"
      aria-label="Approval inbox"
    >
      <p role="status" aria-live="polite" className="text-sm font-medium">
        {visible.length
          ? `${visible.length} pending approval${visible.length === 1 ? '' : 's'}`
          : 'No pending approvals'}
      </p>
      {error && (
        <p role="alert" className="break-words text-sm">
          {error}
        </p>
      )}
      {visible.map((approval) => (
        <DelegatedRequest
          key={approval.requestId}
          approval={approval}
          request={request}
          refresh={refresh}
        />
      ))}
    </section>
  );
}
