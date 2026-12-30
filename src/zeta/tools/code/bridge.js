// Evaluated by the trusted loader outside the script's lexical scope.
(names => {
  'use strict';
  const read = Javy.IO.readSync, write = Javy.IO.writeSync;
  const encode = new TextEncoder().encode.bind(new TextEncoder());
  const decode = new TextDecoder().decode.bind(new TextDecoder());
  const stringify = JSON.stringify, parse = JSON.parse, assign = Object.assign;
  const Bytes = Uint8Array, Err = Error, P = Promise, then = P.prototype.then, apply = Reflect.apply;
  const enqueue = then.bind(P.resolve());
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
    const bytes = encode(stringify(frame) + '\n');
    if (bytes.length > max) throw new Err('request frame too large');
    if (write(1, bytes) !== bytes.length) throw new Err('short bridge write');
  }
  // Split text to keep each escaped transport frame bounded.
  function stream(op, text) {
    for (let i = 0; i < text.length;) {
      let j = Math.min(i + 8192, text.length);
      // Never end a frame on a high surrogate: the host decodes each frame alone.
      if (j < text.length && (text.charCodeAt(j - 1) & 0xFC00) === 0xD800) j -= 1;
      send({op, text: text.slice(i, j), end: j === text.length});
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
  const hasTool = fromTool.has.bind(fromTool), getTool = fromTool.get.bind(fromTool), setTool = fromTool.set.bind(fromTool);
  function settle(item, reply) {
    if (reply.ok) item.resolve(reply.value);
    else if (typeof reply.rejected === 'string') item.reject(assign(item.failure, {message: reply.rejected}));
    else {
      setTool(item.failure, {name: reply.error.name, content: reply.error.content});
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
      queue.push({request, resolve, reject, failure: new Err()});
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
    const text = (value, cap = 1024) => typeof value === 'string' ? value.slice(0, cap) : '';
    const thrown = error !== null && (typeof error === 'object' || typeof error === 'function');
    const toolError = thrown && hasTool(error) ? getTool(error) : null;
    // A thrown primitive is shown as its text; symbols have no implicit text.
    let name = '', message = thrown ? '' : text(typeof error === 'symbol' ? 'symbol' : `${error}`), stack = '';
    if (toolError) [name, message] = [text(toolError.name), text(toolError.content, 1025)];
    try {
      if (toolError) stack = text(error.stack);
      else if (thrown) [name, message, stack] = [text(error.name), text(error.message), text(error.stack)];
    } catch (_) { /* getters may throw; report what was read */ }
    send({op: 'error', name, message, stack, tool: toolError !== null});
  }
  // Captured `then`: the script cannot replace the handler that reports its failure.
  return main => { apply(then, main(), [undefined, report]); };
})
