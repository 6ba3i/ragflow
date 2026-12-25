export function createApprovalDelegation({ devices, sessions }) {
  function current(device) {
    return device && devices.get(device.id) === device && device.expires > Date.now();
  }

  function live(session) {
    return sessions.get(session.id) === session && current(session.owner) &&
      !session.finished && !session.failing && !session.stopping;
  }

  function ownerSession(session, owner) {
    if (!current(owner) || !owner.local || owner.approvalOnly || session.owner !== owner || !live(session)) {
      throw Object.assign(new Error('Only the local chat owner can delegate approvals'), { status: 403 });
    }
  }

  function grantFor(session) {
    const grant = session.approvalDelegate;
    const target = grant && devices.get(grant.deviceId);
    if (!grant || !live(session) || grant.generation !== session.generation ||
        !current(target) || target.local || grant.expires <= Date.now()) {
      delete session.approvalDelegate;
      return null;
    }
    return grant;
  }

  function get(session, owner) {
    ownerSession(session, owner);
    const grant = grantFor(session);
    return grant ? { deviceId: grant.deviceId, expires: grant.expires } : { deviceId: '', expires: 0 };
  }

  function set(session, owner, deviceId) {
    ownerSession(session, owner);
    if (deviceId === '') {
      delete session.approvalDelegate;
      return { deviceId: '', expires: 0 };
    }
    const target = typeof deviceId === 'string' && devices.get(deviceId);
    if (!current(target) || target.local) {
      throw Object.assign(new Error('Select a currently paired remote device'), { status: 400 });
    }
    session.approvalDelegate = {
      deviceId: target.id,
      generation: session.generation,
      expires: Math.min(owner.expires, target.expires),
    };
    return get(session, owner);
  }

  function authorized(session, device) {
    return current(device) && !device.local && grantFor(session)?.deviceId === device.id;
  }

  function pendingApproval(session, pending) {
    return !session.cancelTimer && pending.kind === 'approval' && pending.generation === session.generation &&
      pending.turn === session.turn && pending.event?.expiresAt > Date.now();
  }

  function inbox(device) {
    const approvals = [];
    if (!current(device) || device.local) return { approvals };
    for (const session of sessions.values()) {
      if (!authorized(session, device)) continue;
      for (const [requestId, pending] of session.pendingApprovals) {
        if (!pendingApproval(session, pending)) continue;
        // Bound each poll even when many chats are waiting for approval.
        if (approvals.length >= 16) return { approvals };
        const event = pending.event;
        const { capturePaths: _paths, saveChanges: _save, ...params } = event.params;
        approvals.push({
          requestId,
          provider: session.provider,
          event: {
            requestId,
            nativeMethod: event.nativeMethod,
            params,
            expiresAt: event.expiresAt,
          },
        });
      }
    }
    return { approvals };
  }

  function resolve(device, requestId) {
    if (typeof requestId === 'string') {
      for (const session of sessions.values()) {
        if (!authorized(session, device)) continue;
        const pending = session.pendingApprovals.get(requestId);
        if (pending && pendingApproval(session, pending)) return session;
      }
    }
    throw Object.assign(new Error('Approval expired, revoked, or already answered'), { status: 409 });
  }

  return { get, set, inbox, resolve };
}
