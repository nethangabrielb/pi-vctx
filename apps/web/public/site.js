function selectLinkedAgent() {
  const agent = location.hash.slice(1);
  if (agent === 'pi' || agent === 'omp') {
    const radio = /** @type {HTMLInputElement} */ (document.querySelector('input[value="' + agent + '"]'));
    radio.checked = true;
  }
}
selectLinkedAgent();
window.addEventListener('hashchange', selectLinkedAgent);

const advance = /** @type {HTMLButtonElement} */ (document.querySelector('#advance'));
const tape = /** @type {HTMLElement} */ (document.querySelector('#demo'));
const restored = /** @type {HTMLElement} */ (tape.querySelector('.restored'));
/** @param {string} id */
const field = id => /** @type {HTMLElement} */ (document.getElementById(id));
const steps = [
  {
    history: 52,
    retrieved: 0,
    stage: field('stage').textContent,
    event: field('event').textContent,
    trace: field('trace').textContent,
    action: field('action').textContent,
  },
  {
    history: 2,
    retrieved: 0,
    stage: 'Archived on disk',
    event: 'A 2k capsule replaces 52k of older turns. The original test output stays on disk under obs_042.',
    trace: 'gen_001  ·  archived turns\nobs_041  ·  file reads\nobs_042  ·  npm test (failed)',
    action: 'Retrieve test output →',
  },
  {
    history: 2,
    retrieved: 1,
    stage: 'Test output retrieved',
    event: 'The agent retrieves just the 1k test result. It appears at the end of the prompt, leaving earlier turns intact.',
    trace: 'read_ref({ id: "obs_042" })\nFAIL  parser.test.ts:42\nExpected 200, received 400',
    action: 'Reset example ↺',
  },
];
let index = 0;
advance.disabled = false;
advance.addEventListener('click', () => {
  index = (index + 1) % steps.length;
  const step = steps[index];
  const used = step.history + 40 + step.retrieved;
  tape.style.setProperty('--history', step.history + '%');
  tape.style.setProperty('--retrieved', step.retrieved + '%');
  restored.hidden = !step.retrieved;
  field('history').textContent = (index ? 'Capsule' : 'Older turns') + ' · ' + step.history + 'k';
  field('used').textContent = used + 'k';
  field('free').textContent = 'Free · ' + (100 - used) + 'k';
  field('frame').textContent = '0' + (index + 1) + ' / 03';
  field('stage').textContent = step.stage;
  field('event').textContent = step.event;
  field('trace').textContent = step.trace;
  tape.toggleAttribute('data-folded', index !== 0);
  field('ref-name').textContent = ['history', 'gen_001', 'obs_042'][index];
  field('ref-size').textContent = (step.retrieved || step.history) + 'k';
  field('ref-type').textContent = ['OLDER TURNS', 'CAPSULE', 'TEST OUTPUT'][index];
  field('ref-action').textContent = step.retrieved ? 'obs_042 → prompt tail' : '52k → 2k in the prompt';
  field('action').textContent = step.action;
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
