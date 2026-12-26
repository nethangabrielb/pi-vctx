const steps = [
  {
    tokens: 42,
    event: 'VCTX replaces 52k tokens of older work with a 2k capsule. The original output stays on disk.',
    trace: 'gen_001  ·  archived turns\nobs_041  ·  file reads\nobs_042  ·  npm test (failed)',
    action: 'Retrieve test output →',
  },
  {
    tokens: 43,
    event: 'The agent requests the 1k test result. It returns at the end of the prompt without rewriting earlier turns.',
    trace: 'read_ref({ id: "obs_042" })\nFAIL  parser.test.ts:42\nExpected 200, received 400',
    action: 'Reset example',
  },
];

const advance = /** @type {HTMLButtonElement} */ (document.querySelector('#advance'));
const meter = /** @type {HTMLMeterElement} */ (document.querySelector('meter'));
const usage = /** @type {HTMLElement} */ (document.querySelector('#used'));
const description = /** @type {HTMLElement} */ (document.querySelector('#event'));
const trace = /** @type {HTMLElement} */ (document.querySelector('#trace'));
steps.push({
  tokens: meter.value,
  event: description.textContent,
  trace: trace.textContent,
  action: advance.textContent,
});
let next = 0;
advance.hidden = false;
advance.addEventListener('click', () => {
  const step = steps[next];
  meter.value = step.tokens;
  usage.textContent = step.tokens + 'k';
  description.textContent = step.event;
  trace.textContent = step.trace;
  advance.textContent = step.action;
  next = (next + 1) % steps.length;
});

if (navigator.clipboard?.writeText) {
  for (const block of document.querySelectorAll('.command')) {
    const code = /** @type {HTMLElement} */ (block.querySelector('code'));
    const copy = document.createElement('button');
    copy.textContent = 'Copy';
    copy.setAttribute('aria-live', 'polite');
    block.append(copy);
    let reset = 0;
    copy.addEventListener('click', async () => {
      clearTimeout(reset);
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = 'Copied';
      } catch {
        window.getSelection()?.selectAllChildren(code);
        copy.textContent = 'Copy manually';
      }
      reset = window.setTimeout(() => { copy.textContent = 'Copy'; }, 2500);
    });
  }
}
