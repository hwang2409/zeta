// Evaluated by the trusted loader outside the script's lexical scope.
(names => {
  'use strict';
  const read = Javy.IO.readSync, write = Javy.IO.writeSync;
  const encode = new TextEncoder().encode.bind(new TextEncoder());
  const decode = new TextDecoder().decode.bind(new TextDecoder());
  const stringify = JSON.stringify, parse = JSON.parse, assign = Object.assign;
  const Bytes = Uint8Array, Err = Error, P = Promise, then = P.prototype.then, apply = Reflect.apply;
  const enqueue = then.bind(P.resolve());
  const slice = String.prototype.slice, charCodeAt = String.prototype.charCodeAt, min = Math.min;
  const byteLength = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Bytes.prototype), 'length').get;
  const text = (value, cap = 1024) => typeof value === 'string' ? apply(slice, value, [0, cap]) : '';
  const max = 65536, limit = 1048576;
  for (const name of ['Javy', 'console', 'Date', 'performance', 'Intl']) {
    if (!Reflect.deleteProperty(globalThis, name)) throw new Err(`cannot remove ${name}`);
  }
  delete Math.random;

  // Matches JSON.stringify for undefined: object fields are dropped, array elements
  // become null, and root undefined becomes null; functions, symbols, and non-finite
  // numbers still throw.
  function json(value) {
    const text = stringify(value, (_, v) => {
      if (typeof v === 'function' || typeof v === 'symbol' ||
          (typeof v === 'number' && !Number.isFinite(v))) throw new Err('value must be JSON-compatible');
      return v;
    });
    return text === undefined ? 'null' : text;
  }
  function send(frame) {
    // Control frames contain only primitives and must never use guest JSON hooks.
    const bytes = encode(stringify({__proto__: null, ...frame}) + '\n');
    const length = apply(byteLength, bytes, []);
    if (length > max) throw new Err('request frame too large');
    if (write(1, bytes) !== length) throw new Err('short bridge write');
  }
  // Split text to keep each escaped transport frame bounded.
  function stream(op, text) {
    for (let i = 0; i < text.length;) {
      let j = min(i + 8192, text.length);
      // Never end a frame on a high surrogate: the host decodes each frame alone.
      if (j < text.length && (apply(charCodeAt, text, [j - 1]) & 0xFC00) === 0xD800) j -= 1;
      send({op, text: apply(slice, text, [i, j]), end: j === text.length});
      i = j;
    }
  }
  function receive(buffer) {
    function fill(length) {
      for (let i = 0; i < length;) {
        const n = read(0, buffer.subarray(i, length));
        if (n <= 0 || n > length - i) throw new Err('short bridge read');
        i += n;
      }
    }
    fill(4);
    const length = buffer[0] + 256 * buffer[1] + 65536 * buffer[2] + 16777216 * buffer[3];
    if (length > max) throw new Err('response frame too large');
    fill(length);
    return parse(decode(buffer.subarray(0, length)));
  }

  let queue = [];
  const fromTool = new WeakMap();
  const getTool = fromTool.get.bind(fromTool), setTool = fromTool.set.bind(fromTool);
  function settle(item, reply) {
    if (reply.ok) item.resolve(reply.value);
    else if (typeof reply.rejected === 'string') item.reject(assign(item.failure, {message: reply.rejected}));
    else {
      const callId = reply.error.callId;
      setTool(item.failure, {__proto__: null, callId: typeof callId === 'number' ? callId : 0, stack: item.stack});
      item.reject(assign(item.failure, {message: reply.error.content}, reply.error));
    }
  }
  // Sends the queue in batches of at most `limit` request bytes; a bad request fails only its call.
  function flush() {
    const batch = queue;
    let sent = [], size = 0;
    queue = [];
    function run() {
      const items = sent, buffer = new Bytes(max), replies = [];
      sent = [];
      size = 0;
      send({op: 'run'});
      for (let i = 0; i < items.length; i++) replies[i] = receive(buffer);
      for (let i = 0; i < items.length; i++) settle(items[i], replies[i]);
    }
    try {
      for (const item of batch) {
        const length = encode(item.request).length;
        if (length > limit) {
          item.reject(assign(item.failure, {message: 'tool request exceeds 1 MiB'}));
          continue;
        }
        if (size + length > limit) run();
        stream('call', item.request);
        sent.push(item);
        size += length;
      }
      if (sent.length) run();
    } catch (error) {
      for (const item of batch) item.reject(error);
    }
  }
  function call(tool, args) {
    return new P((resolve, reject) => {
      const request = json({tool, args: args === undefined ? {} : args});
      // Created here so its stack names the script line of the call.
      const failure = new Err();
      queue.push({request, resolve, reject, failure, stack: text(failure.stack)});
      if (queue.length === 1) enqueue(flush);
    });
  }
  const tools = {call};
  for (const name of names) tools[name] = args => call(name, args);
  Object.defineProperties(globalThis, {
    tools: {value: Object.freeze(tools)},
    output: {value: value => {
      const text = json(value);
      if (encode(text).length > limit) throw new Err('output exceeds 1 MiB');
      stream('output', text);
    }},
  });
  // The host formats the report and decides whether the message may reach the model.
  function report(error) {
    const thrown = error !== null && (typeof error === 'object' || typeof error === 'function');
    const tool = thrown ? getTool(error) : undefined;
    if (tool) {
      // No reads from the guest-visible Error after it has been returned to the script.
      send({op: 'error', name: '', message: '', stack: tool.stack, tool: tool.callId});
      return;
    }
    // A thrown primitive is shown as its text; symbols have no implicit text.
    let name = '', message = thrown ? '' : text(typeof error === 'symbol' ? 'symbol' : `${error}`), stack = '';
    try {
      if (thrown) {
        name = text(error.name);
        message = text(error.message);
        stack = text(error.stack);
      }
    } catch (_) { /* getters may throw; report what was read */ }
    send({op: 'error', name, message, stack, tool: 0});
  }
  // Captured `then`: the script cannot replace the handler that reports its failure.
  return main => { apply(then, main(), [undefined, report]); };
})
