// Both HTTP and WebSocket proxy requests must belong to this browser's pairing.
export function desktopAccess(devPort, port) {
  /** @param {import('node:http').IncomingMessage} request */
  return async function check({ headers, socket, url }) {
    const site = headers['sec-fetch-site'];
    const origin = `http://${headers.host}`;
    if (
      !headers.host ||
      (headers.origin && headers.origin !== origin) ||
      (site && site !== 'same-origin' && site !== 'none')
    )
      return false;

    const cookies =
      headers.cookie?.split(';').map((value) => value.trim()) ?? [];
    const prefix = `ragflow_dev_${devPort}=`;
    const ticket = cookies
      .find((value) => value.startsWith(prefix))
      ?.slice(prefix.length);
    const forwarded = cookies.filter(
      (value) => !value.startsWith('ragflow_dev_'),
    );
    if (forwarded.length) headers.cookie = forwarded.join('; ');
    else delete headers.cookie;

    if (
      ['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(socket.remoteAddress) &&
      (headers.host === `127.0.0.1:${devPort}` ||
        headers.host === `localhost:${devPort}` ||
        headers.host === `[::1]:${devPort}`)
    )
      return;

    // Admin is a separate server, outside the Desktop workspace.
    if (
      !ticket ||
      !port ||
      !socket.remoteAddress ||
      url?.startsWith('/api/v1/admin')
    )
      return false;
    try {
      const access = await fetch(`http://127.0.0.1:${port}/dev/workspace`, {
        method: 'POST',
        redirect: 'error',
        signal: AbortSignal.timeout(3000),
        headers: {
          'X-Desktop-Origin': origin,
          'X-Desktop-Address': socket.remoteAddress,
          'X-Desktop-Ticket': ticket,
        },
      });
      if (access.status === 204) return;
    } catch {
      // A stopped bridge cannot authorize the desktop API.
    }
    return false;
  };
}
