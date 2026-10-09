// Browser side: loads the RudderStack JavaScript SDK and forwards its anonymousId (plus a demo
// user ID) to the backend, so the server's AI events join the browser profile.
const USER_ID = 'demo_user_1'; // demo: use your signed-in user's ID

const { writeKey, dataPlaneUrl, configUrl } = await (await fetch('/config')).json();
const anonymousId = await loadRudderStack(writeKey, dataPlaneUrl, configUrl);

const log = document.querySelector('#log');
const input = document.querySelector('#message');
let conversationId = null;

const form = document.querySelector('#chat');
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || form.inert) return;
  form.inert = true; // one request at a time, so every message joins the same conversation
  input.value = '';
  addMessage('user', message);
  const reply = addMessage('assistant', '');

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: identityHeaders({ 'content-type': 'application/json' }),
      body: JSON.stringify({ message, conversation_id: conversationId }),
    });
    conversationId = response.headers.get('x-conversation-id');
    const interactionId = response.headers.get('x-interaction-id');

    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      reply.textContent += value;
    }
    addFeedback(reply, interactionId, conversationId);
  } catch (error) {
    reply.textContent += `\n[Request failed: ${error.message}]`;
  } finally {
    form.inert = false;
    input.focus();
  }
});

function identityHeaders(headers) {
  return anonymousId ? { ...headers, 'x-user-id': USER_ID, 'x-anonymous-id': anonymousId } : { ...headers, 'x-user-id': USER_ID };
}

function addMessage(role, text) {
  const node = document.createElement('div');
  node.className = `msg ${role}`;
  node.textContent = text;
  log.append(node);
  return node;
}

function addFeedback(reply, interactionId, conversation) {
  const bar = document.createElement('div');
  bar.className = 'feedback';
  for (const [label, helpful] of [['👍', true], ['👎', false]]) {
    const button = document.createElement('button');
    button.textContent = label;
    button.setAttribute('aria-label', helpful ? 'Helpful' : 'Not helpful');
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', async () => {
      bar.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
      await fetch('/api/feedback', {
        method: 'POST',
        headers: identityHeaders({ 'content-type': 'application/json' }),
        body: JSON.stringify({ interaction_id: interactionId, conversation_id: conversation, helpful }),
      });
    });
    bar.append(button);
  }
  reply.after(bar);
}

// A compact form of the official v3 loading snippet (modern browsers only): queue calls until
// the SDK loads from the CDN, then resolve with its anonymousId.
function loadRudderStack(key, url, configUrl) {
  const methods = ['load', 'ready', 'page', 'track', 'identify', 'alias', 'group', 'reset', 'setAnonymousId'];
  const ra = (window.rudderanalytics = []);
  for (const method of methods) ra[method] = (...args) => ra.push([method, ...args]);
  window.rudderAnalyticsBuildType = 'modern';
  const script = document.createElement('script');
  script.src = 'https://cdn.rudderlabs.com/v3/modern/rsa.min.js';
  script.async = true;
  document.head.append(script);
  return new Promise((resolve) => {
    ra.load(key, url, configUrl ? { configUrl } : {});
    ra.identify(USER_ID);
    ra.page();
    ra.ready(() => resolve(window.rudderanalytics.getAnonymousId()));
    setTimeout(() => resolve(null), 5000); // SDK blocked or offline: chat still works, unstitched
  });
}
