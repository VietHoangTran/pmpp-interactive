// Browser check for spaced review, the summary page, theme switching and every route.
// The progress file is faked in both directions, so the real one is untouched.
// Usage: node e2e/app-review.mjs   (CHAPTERS=ch02,ch05 limits the route sweep)
//
// Every step waits for what it needs (a button, a saved progress file) instead of sleeping a
// fixed time, and a step that cannot run is reported as a failed check, never a crash, so the
// route sweep always runs to the end.
import { open, goto, answerQuestion, stubProgress } from './browser.mjs';

const day = (offset) => {
  const d = new Date();
  d.setDate(d.getDate() + offset);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
};
// Two questions due (one overdue), one not yet due.
const seeded = {
  version: 1,
  sections: { 'ch05/5.1': { visited: '2026-01-01T00:00:00.000Z', done: true } },
  answers: {},
  review: {
    'ch05/start/q-rowmajor': { box: 1, due: day(-2), seen: 2, lapses: 0 },
    'ch05/start/q-barrier': { box: 0, due: day(0), seen: 1, lapses: 1 },
    'ch05/5.1/q-regime': { box: 2, due: day(5), seen: 3, lapses: 0 },
  },
};

const { browser, page: firstPage, errors } = await open({ width: 1440, height: 1000 });
let page = firstPage;
let puts = await stubProgress(page, { seed: seeded });

const fail = [];
const check = (name, ok, detail = '') => {
  console.log((ok ? 'ok   ' : 'FAIL ') + name + (ok ? '' : '  ' + detail));
  if (!ok) fail.push(name);
};
const body = () => page.$eval('.page', (e) => e.textContent).catch(() => '');
/** Runs one part of the check; an exception becomes a failed check and the script goes on. */
async function step(name, fn) {
  try {
    await fn();
  } catch (e) {
    check(`${name}: the step ran to the end`, false, String(e?.message ?? e).split('\n')[0] + ` | page: ${(await body()).slice(0, 160)}`);
  }
}
/** Waits until a button with exactly this text is there and enabled, then clicks it. */
async function clickButton(text, timeout = 10000) {
  await page.waitForFunction(
    (t) => [...document.querySelectorAll('button')].some((b) => b.textContent.trim() === t && !b.disabled),
    { timeout },
    text,
  );
  await page.evaluate((t) => [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === t && !b.disabled).click(), text);
}
/** Waits for a save of the progress file that satisfies `ok`; returns it, or the last one after the timeout. */
async function savedWhere(ok, timeout = 5000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    const hit = [...puts].reverse().find((p) => p && ok(p));
    if (hit) return hit;
    await new Promise((r) => setTimeout(r, 50));
  }
  return puts.at(-1);
}
const waitText = (text, timeout = 10000) =>
  page.waitForFunction((t) => document.querySelector('.page')?.textContent.includes(t), { timeout }, text);

// ---- rail reflects progress ----
await step('rail', async () => {
  await goto(page, 'ch05/5.1');
  check('rail shows how many reviews are due', (await page.$eval('.rail', (e) => e.textContent)).includes('2 due'));
  check('rail ticks a finished section', (await page.$eval('.rail nav a[aria-current="page"]', (e) => e.textContent)).includes('✓'));
});

// ---- review session ----
await step('review session', async () => {
  await goto(page, 'review');
  check('review starts with the most overdue question', (await body()).includes('Question 1 of 2') && (await body()).includes('By how many array elements'));
  check('review does not prefill or reveal earlier answers', !(await body()).includes('Correct.') && (await page.$eval('.q input[type=number]', (e) => e.value)) === '');
  await answerQuestion(page, 'ch05/start/q-rowmajor', 6);
  const r1 = (await savedWhere((p) => p.review?.['ch05/start/q-rowmajor']?.box === 2))?.review?.['ch05/start/q-rowmajor'];
  check('a right answer moves the item up a box and pushes it out a week', r1?.box === 2 && r1.due === day(7), JSON.stringify(r1));
  await clickButton('Next question');
  await waitText('Question 2 of 2');
  check('second due question appears', (await body()).includes('Question 2 of 2') && (await body()).includes('__syncthreads()'));
  await answerQuestion(page, 'ch05/start/q-barrier', 2);
  const last = await savedWhere((p) => p.review?.['ch05/start/q-barrier']?.seen === 2);
  const r2 = last?.review?.['ch05/start/q-barrier'];
  check('a wrong answer sends the item back to box 0, due tomorrow, and counts a lapse', r2?.box === 0 && r2.due === day(1) && r2.lapses === 2, JSON.stringify(r2));
  check('the item not yet due was left alone', last?.review?.['ch05/5.1/q-regime']?.due === day(5), JSON.stringify(last?.review?.['ch05/5.1/q-regime']));
  await clickButton('Finish');
  await waitText('That was the last one due today.').catch(() => undefined);
  check('the session ends cleanly', (await body()).includes('That was the last one due today.'), (await body()).slice(0, 200));
});

// ---- summary page ----
await step('summary page', async () => {
  await goto(page, 'ch05/wrap');
  const r = await answerQuestion(page, 'ch05/wrap/q-transpose', 2);
  check('summary: the transpose defect question accepts "only B = 1"', r.correct === true, r.verdict.slice(0, 120));
  check('summary maps all twelve book exercises', (await body()).includes("The book's exercises") && (await page.$$('.page table.data tbody tr')).length >= 10);
});

// ---- theme ----
await step('theme', async () => {
  const bg = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const before = await bg();
  await page.evaluate(() => [...document.querySelectorAll('.rail button')].find((b) => / theme$/.test(b.textContent)).click());
  await page.waitForFunction((b) => getComputedStyle(document.body).backgroundColor !== b, { timeout: 3000 }, before).catch(() => undefined);
  check('theme button switches between light and dark', (await bg()) !== before);
});

// ---- language, persisted preference, and progress shared with the English lesson ----
await step('language', async () => {
  const languagePicker = '.rail select';
  await goto(page, '');
  check('English is the default on the home page', (await body()).includes('From tensors to kernels'));
  await page.select(languagePicker, 'vi');
  await waitText('Từ tensor đến kernel');
  check('Vietnamese mode translates the course map', (await body()).includes('Lộ trình toàn khóa') && (await body()).includes('Kernel lượng tử hóa'));

  await page.reload({ waitUntil: 'domcontentloaded' });
  await waitText('Lộ trình toàn khóa');
  check('Vietnamese mode survives reload', await page.$eval('html', (el) => el.lang) === 'vi');

  await goto(page, 'ch01/start');
  await waitText('Vì sao có hai hướng thiết kế bộ xử lý');
  const quiz = '[data-question="ch01/start/q-batch"]';
  await page.click(quiz + ' input[data-written-index="0"]');
  await page.click(quiz + ' button.primary');
  await waitText('Đúng.');
  check('the first Vietnamese quiz uses the original answer key',
    (await savedWhere((p) => p.answers?.['ch01/start/q-batch']?.correct === true))?.answers?.['ch01/start/q-batch']?.value === 0);

  const captionToggle = await page.$$('.scene .check input[type=checkbox]');
  await captionToggle[1].click();
  await waitText('Bắt đầu với một ngân sách công suất cố định');
  check('the first animation offers Vietnamese captions', await page.$eval('.scene .caption', (el) => el.lang) === 'vi');

  const sceneAudio = '.scene audio';
  await page.waitForFunction(() => document.querySelector('.scene footer')?.textContent.includes('Thuyết minh tiếng Việt'));
  await page.click('.scene .primary');
  await page.waitForFunction((selector) => {
    const audio = document.querySelector(selector);
    return audio?.currentSrc.endsWith('two-designs-1.vi.m4a') && audio.currentTime > 0;
  }, { timeout: 10000 }, sceneAudio);
  check('Vietnamese narration plays its own audio file',
    await page.$eval(sceneAudio, (el) => el.duration > 0 && !el.paused));

  await page.setViewport({ width: 390, height: 900, deviceScaleFactor: 1 });
  check('the Vietnamese introductory lesson fits a phone viewport', await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1));
  await page.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 1 });
  await page.select(languagePicker, 'en');
  await waitText('Why there are two kinds of processor');
  check('returning to English keeps the answer on the same page',
    (await page.$eval(quiz + ' .verdict', (el) => el.textContent)).includes('Correct.'));
  await page.click('.scene .primary');
  await page.waitForFunction((selector) => {
    const audio = document.querySelector(selector);
    return audio?.currentSrc.endsWith('two-designs-1.mp3') && audio.currentTime > 0;
  }, { timeout: 10000 }, sceneAudio);
  check('English narration still plays the original file',
    await page.$eval(sceneAudio, (el) => el.duration > 0 && !el.paused));

  await goto(page, 'ch01/1.3');
  const amdahl = '[data-question="ch01/1.3/q-kernelneeded"]';
  const originalResult = await page.$eval('.bench [data-out="overall"]', (el) => el.textContent);
  await page.select(languagePicker, 'vi');
  await waitText('Tìm tỷ phần song song nhỏ nhất');
  check('Amdahl uses the same model in both languages',
    await page.$eval('.bench [data-out="overall"]', (el) => el.textContent) === originalResult);
  await page.type(amdahl + ' input[type=number]', '96');
  await page.click(amdahl + ' button.primary');
  await waitText('Đúng.');
  check('the localized Amdahl lesson keeps the numeric answer key',
    (await savedWhere((p) => p.answers?.['ch01/1.3/q-kernelneeded']?.correct === true))?.answers?.['ch01/1.3/q-kernelneeded']?.value === 96);
  await page.select(languagePicker, 'en');
  await waitText('Find the smallest parallel fraction');
  check('the translated answer carries over to the English module',
    (await page.$eval(amdahl + ' .verdict', (el) => el.textContent)).includes('Correct.'));

  await page.select(languagePicker, 'vi');
  await goto(page, 'ch01/1.7');
  await waitText('Những chương cần đọc cho từng mục tiêu');
  const attention = await page.$('[data-role="goals"] button:nth-child(2)');
  await attention.click();
  await page.waitForSelector('[data-role="order"] [data-item="20"]');
  check('the Vietnamese reading map guides the learner to the same chapter',
    (await page.$eval('[data-role="order"] [data-item="20"]', (el) => el.textContent)).includes('Mô hình ngôn ngữ lớn'));
  await goto(page, 'ch01/wrap');
  check('the Vietnamese summary is available', (await body()).includes('Ôn tập tổng hợp'));

  await goto(page, 'ch05/5.1');
  check('a newly translated lesson opens with its saved completion mark',
    (await body()).includes('Tính cường độ cho một kernel quen thuộc') &&
    (await page.$eval('.rail nav a[aria-current="page"]', (el) => el.textContent)).includes('✓'));
  await page.select(languagePicker, 'en');
});

// ---- localized chapter 2 views use the same simulation and answer data ----
await step('Vietnamese chapter 2', async () => {
  const picker = '.rail select';
  await goto(page, 'ch02/start');
  await page.select(picker, 'vi');
  await waitText('Kernel bạn sẽ tự viết');
  check('the Vietnamese chapter 2 introduction keeps the CUDA example',
    (await body()).includes('vecAddKernel') && !(await body()).includes('Nội dung bài này hiện có bằng tiếng Anh.'));

  await goto(page, 'ch02/2.1');
  await page.click('[data-op-choice="inplace"]');
  await page.waitForSelector('[data-explorer][data-op="inplace"]');
  check('the Vietnamese data-parallelism explorer marks the in-place sum as a dependency chain',
    (await page.$eval('[data-out="bin"]', (el) => el.textContent)) === 'Chuỗi phụ thuộc');
  const [, caption] = await page.$$('.scene .check input[type=checkbox]');
  if (!(await caption.evaluate((el) => el.checked))) await caption.click();
  await waitText('Đây là 8 số và hai vòng lặp');
  check('the data-parallelism animation displays a Vietnamese caption',
    await page.$eval('.scene .caption', (el) => el.lang) === 'vi');

  await goto(page, 'ch02/2.2');
  await clickButton('Từng bước');
  await clickButton('Từng bước');
  check('the Vietnamese timeline keeps a grid queued after its asynchronous launch',
    await page.$eval('[data-out="grid-A"]', (el) => el.dataset.state === 'queued' && el.textContent === 'đang chờ'));

  await goto(page, 'ch02/2.3');
  check('the Vietnamese traffic model keeps the same transfer counts',
    await page.$eval('[data-cell="in-transparent"]', (el) => el.textContent) === '6' &&
    await page.$eval('[data-cell="in-resident"]', (el) => el.textContent) === '4');
  await goto(page, 'ch02/2.4');
  await waitText('Quy trình chép sang và chép về');
  await clickButton('Từng bước');
  check('the translated memory stepper describes the allocated byte count',
    (await page.$eval('[data-out="says"]', (el) => el.textContent)).includes('32 byte'));
  check('the Vietnamese defect exercise presents all seven choices',
    await page.$$eval('[data-defect]', (choices) => choices.length === 7 &&
      choices.some((choice) => choice.textContent.includes('Hai đối số đầu'))));
  await goto(page, 'ch02/2.5');
  await page.waitForSelector('[data-stepper]');
  await page.click('[data-stepper] input[type="checkbox"]');
  for (let line = 0; line < 3; line++) await page.click('[data-stepper] button.primary');
  check('the Vietnamese kernel stepper reports the six out-of-bounds accesses',
    (await page.$eval('[data-stepper] [data-out="said"]', (el) => el.textContent)).includes('6 lượt truy cập nằm ngoài các mảng') &&
    (await page.$eval('[data-stepper] [data-fact="guard"]', (el) => el.textContent)).includes('đã bỏ'));
  await goto(page, 'ch02/2.6');
  const calculator = 'section[aria-label="Tính số khối cần khởi chạy"]';
  await page.$eval(calculator + ' [data-expr="trunc"] input', (input) => input.click());
  check('the Vietnamese launch calculator shows the elements lost to integer division',
    await page.$eval(calculator + ' [data-out="lost"]', (el) => el.textContent.trim()) === '232' &&
    (await page.$eval(calculator + ' [data-out="summary"]', (el) => el.textContent)).includes('Không có luồng nào ghi các phần tử từ 768 đến 999'));
  await goto(page, 'ch02/2.7');
  await page.click('[data-in="cubin-fits"]');
  await page.click('[data-stage-choice="run"]');
  check('the Vietnamese compiler stepper describes the CUDA JIT path',
    (await page.$eval('[data-out="title"]', (el) => el.textContent)).includes('driver biên dịch PTX') &&
    (await page.$eval('[data-box="jit"]', (el) => el.textContent)).includes('mã máy cho GPU này'));
  await goto(page, 'ch02/labs');
  await waitText('Cách chạy các lab');
  check('the lab page uses the Vietnamese shared controls and links all four guides',
    (await page.$eval('[data-work="ch02/lab1_vecadd"]', (el) => el.textContent)).includes('Bài của bạn') &&
    await page.$$eval('.prose a[href*="README.vi.md"]', (links) => links.length) === 4);
  await goto(page, 'ch02/wrap');
  await waitText('Kiến thức cần mang sang chương sau');
  await goto(page, 'ch03/start');
  await waitText('Ôn lại Chương 2');
  await goto(page, 'ch03/3.1');
  const grid = 'section[aria-label="Khám phá lưới"]';
  await page.$eval(grid + ' [data-preset="b1-1-128"]', (button) => button.click());
  await page.select(grid + ' select', 'cuda-doc');
  check('the Vietnamese grid explorer reports the CUDA z limit',
    (await page.$eval(grid + ' [data-clause="block-dim"]', (el) => el.textContent)).includes('blockDim.z bằng 128'));
  await goto(page, 'ch03/3.2');
  const threadMap = '#ch03-thread-map';
  await page.$eval(threadMap + ' input[type="checkbox"]', (input) => input.click());
  check('the Vietnamese thread map reports missing pixels when the grid axes are swapped',
    (await page.$eval(threadMap + ' [data-total="unreached"]', (el) => el.textContent)).includes('744 điểm ảnh chưa được ghi'));
  await goto(page, 'ch03/labs');
  const guides = await page.$$eval('.prose a[href*="README.vi.md"]', (links) =>
    Promise.all(links.map(async (link) => {
      const response = await fetch(link.href);
      return response.ok && /^# Lab 3\.[1-5] [·—] /.test(await response.text());
    })),
  );
  check('all five Vietnamese chapter 3 lab guides can be opened', guides.length === 5 && guides.every(Boolean));
  await goto(page, 'ch03/wrap');
  await waitText('Bài kiểm tra tổng hợp');
  const cornerId = 'ch03/wrap/q-corner3d';
  const corner = await answerQuestion(page, cornerId, 27);
  check('the Vietnamese chapter 3 quiz accepts the same answer as English',
    corner.correct && corner.verdict.includes('27'));
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the chapter 3 quiz answer',
    await page.$eval(`[data-question="${cornerId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch04/labs');
  const ch04Guides = await page.$$eval('.prose a[href*="README.vi.md"]', (links) =>
    Promise.all(links.map(async (link) => {
      const response = await fetch(link.href);
      return response.ok && /^# Lab 4\.[1-4] [·—] /.test(await response.text());
    })),
  );
  check('all four Vietnamese chapter 4 lab guides can be opened', ch04Guides.length === 4 && ch04Guides.every(Boolean));
  await goto(page, 'ch04/wrap');
  await waitText('Bài kiểm tra tổng hợp');
  const packId = 'ch04/wrap/q-pack';
  const pack = await answerQuestion(page, packId, 5);
  check('the Vietnamese chapter 4 quiz accepts the same answer as English',
    pack.correct && pack.verdict.includes('5'));
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the chapter 4 quiz answer',
    await page.$eval(`[data-question="${packId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch05/labs');
  const ch05Guides = await page.$$eval('.prose a[href*="README.vi.md"]', (links) =>
    Promise.all(links.map(async (link) => {
      const response = await fetch(link.href);
      return response.ok && /^# Lab 5\.[1-5] · /.test(await response.text());
    })),
  );
  check('all five Vietnamese chapter 5 lab guides can be opened', ch05Guides.length === 5 && ch05Guides.every(Boolean));
  await goto(page, 'ch05/wrap');
  await waitText('Bài kiểm tra tổng hợp');
  const flopId = 'ch05/wrap/q-flopb';
  const flop = await answerQuestion(page, flopId, 0.53);
  check('the Vietnamese chapter 5 quiz uses the original numeric answer', flop.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the chapter 5 quiz answer',
    await page.$eval(`[data-question="${flopId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch06/labs');
  const ch06Guides = await page.$$eval('.prose a[href*="README.vi.md"]', (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && new RegExp(`^# Lab 6\\.${i + 1} [·—] `).test(await response.text());
    })),
  );
  check('all five Vietnamese chapter 6 lab guides can be opened in order', ch06Guides.length === 5 && ch06Guides.every(Boolean));
  await goto(page, 'ch06/wrap');
  await waitText('Bài kiểm tra tổng hợp');
  const sectorsId = 'ch06/wrap/q-scores-sectors';
  const sectors = await answerQuestion(page, sectorsId, 32);
  check('the Vietnamese chapter 6 quiz uses the original sector count', sectors.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the chapter 6 quiz answer',
    await page.$eval(`[data-question="${sectorsId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch07/labs');
  const ch07Guides = await page.$$eval('.prose a[href*="README.vi.md"]', (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && new RegExp(`^# Lab 7\\.${i + 1} — `).test(await response.text());
    })),
  );
  check('both Vietnamese chapter 7 lab guides can be opened in order', ch07Guides.length === 2 && ch07Guides.every(Boolean));
  await goto(page, 'ch07/wrap');
  await waitText('Ôn tập tổng hợp');
  const addressesId = 'ch07/wrap/q-warp-index';
  check('the chapter 7 quiz localizes numeric pairs',
    await page.$eval(`[data-question="${addressesId}"] .opts`, (el) => el.textContent.includes('1 và 2.')));
  const addresses = await answerQuestion(page, addressesId, 1);
  check('the Vietnamese chapter 7 quiz uses the original answer', addresses.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the chapter 7 quiz answer',
    await page.$eval(`[data-question="${addressesId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch08/labs');
  const stencilGuide = await page.$eval('.prose a[href*="README.vi.md"]', async (link) => {
    const response = await fetch(link.href);
    return response.ok && /^# Lab 8\.1 — Stencil 3D cơ bản/.test(await response.text());
  });
  check('the Vietnamese stencil lab guide opens', stencilGuide);
  await goto(page, 'ch08/wrap');
  await waitText('Ôn tập tổng hợp');
  const planesId = 'ch08/wrap/q-two-planes';
  const planes = await answerQuestion(page, planesId, 2);
  check('the Vietnamese chapter 8 quiz accepts the original answer', planes.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the chapter 8 quiz answer',
    await page.$eval(`[data-question="${planesId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch09/labs');
  const histogramGuideSelector = '.prose a[href*="README.vi.md"]';
  await page.waitForFunction((selector) => document.querySelectorAll(selector).length === 3, {}, histogramGuideSelector);
  const histogramGuides = await page.$$eval(histogramGuideSelector, (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && (await response.text()).startsWith(`# Lab 9.${i + 1} — `);
    })),
  );
  check('all three Vietnamese histogram lab guides open in order', histogramGuides.every(Boolean));
  await goto(page, 'ch09/wrap');
  await waitText('Ôn tập tổng hợp');
  const exitId = 'ch09/wrap/q-early-exit';
  check('the Vietnamese histogram quiz localizes the lost bin range',
    await page.$eval(`[data-question="${exitId}"] .opts`, (el) => el.textContent.includes('232 đến 255')));
  const exit = await answerQuestion(page, exitId, 1);
  check('the Vietnamese histogram quiz accepts the original answer', exit.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the histogram quiz answer',
    await page.$eval(`[data-question="${exitId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch10/labs');
  const reductionGuideSelector = '.prose a[href*="README.vi.md"]';
  await page.waitForFunction((selector) => document.querySelectorAll(selector).length === 3, {}, reductionGuideSelector);
  const reductionGuides = await page.$$eval(reductionGuideSelector, (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && (await response.text()).startsWith(`# Lab 10.${i + 1} — `);
    })),
  );
  check('all three Vietnamese reduction lab guides open in order', reductionGuides.every(Boolean));
  await goto(page, 'ch10/wrap');
  await waitText('Ôn tập tổng hợp');
  const centreId = 'ch10/wrap/q-centre';
  check('the Vietnamese reduction quiz describes the columns written by thread zero',
    await page.$eval(`[data-question="${centreId}"] .opts`, (el) => el.textContent.includes('0, 256, 512, 768')));
  const centre = await answerQuestion(page, centreId, 1);
  check('the Vietnamese reduction quiz accepts the original answer', centre.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the reduction quiz answer',
    await page.$eval(`[data-question="${centreId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch11/labs');
  const scanGuideSelector = '.prose a[href*="README.vi.md"]';
  await page.waitForFunction((selector) => document.querySelectorAll(selector).length === 6, {}, scanGuideSelector);
  const scanGuides = await page.$$eval(scanGuideSelector, (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && (await response.text()).startsWith(`# Lab 11.${i + 1} — `);
    })),
  );
  check('all six Vietnamese scan lab guides open in order', scanGuides.every(Boolean));
  await goto(page, 'ch11/wrap');
  await waitText('Ôn tập tổng hợp');
  const boundaryId = 'ch11/wrap/q-mass-before';
  check('the Vietnamese scan quiz labels all warp-boundary tokens',
    await page.$eval(`[data-question="${boundaryId}"] .opts`, (el) => el.textContent.includes('32, 64, 96, 128, 160, 192, 224')));
  const boundary = await answerQuestion(page, boundaryId, 1);
  check('the Vietnamese scan quiz accepts the original answer', boundary.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the scan quiz answer',
    await page.$eval(`[data-question="${boundaryId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch12/labs');
  const filterGuideSelector = '.prose a[href*="README.vi.md"]';
  await page.waitForFunction((selector) => document.querySelectorAll(selector).length === 5, {}, filterGuideSelector);
  const filterGuides = await page.$$eval(filterGuideSelector, (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && (await response.text()).startsWith(`# Lab 12.${i + 1}: `);
    })),
  );
  check('all five Vietnamese filter lab guides open in order', filterGuides.every(Boolean));
  await goto(page, 'ch12/wrap');
  await waitText('Ôn tập tổng hợp');
  const bytesId = 'ch12/wrap/q-pairbytes';
  check('the Vietnamese filter quiz keeps the pair width and keep fraction',
    await page.$eval(`[data-question="${bytesId}"]`, (el) => el.textContent.includes('8 byte') && el.textContent.includes('một phần tư')));
  const pairBytes = await answerQuestion(page, bytesId, 30);
  check('the Vietnamese filter quiz accepts the original answer', pairBytes.correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the filter quiz answer',
    await page.$eval(`[data-question="${bytesId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch13/labs');
  await page.waitForSelector(filterGuideSelector);
  check('the Vietnamese merge lab guide opens',
    await page.$eval(filterGuideSelector, async (link) => {
      const response = await fetch(link.href);
      return response.ok && (await response.text()).startsWith('# Lab 13.1: trộn');
    }));
  await goto(page, 'ch13/wrap');
  await waitText('Ôn tập tổng hợp');
  const mergeId = 'ch13/wrap/q-topk-threads';
  check('the Vietnamese merge quiz accepts the original answer', (await answerQuestion(page, mergeId, 7)).correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the merge quiz answer',
    await page.$eval(`[data-question="${mergeId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
  await page.select(picker, 'vi');
  await goto(page, 'ch14/labs');
  await page.waitForFunction((selector) => document.querySelectorAll(selector).length === 3, {}, filterGuideSelector);
  const sortGuides = await page.$$eval(filterGuideSelector, (links) =>
    Promise.all(links.map(async (link, i) => {
      const response = await fetch(link.href);
      return response.ok && (await response.text()).startsWith(`# Lab 14.${i + 1}: `);
    })),
  );
  check('all three Vietnamese sorting lab guides open in order', sortGuides.every(Boolean));
  await goto(page, 'ch14/wrap');
  await waitText('Ôn tập tổng hợp');
  const selectId = 'ch14/wrap/q-select-bin';
  check('the Vietnamese radix select quiz accepts the original answer', (await answerQuestion(page, selectId, 35)).correct);
  await page.select(picker, 'en');
  await waitText('A mixed check');
  check('switching back to English keeps the radix select quiz answer',
    await page.$eval(`[data-question="${selectId}"] .verdict`, (el) => el.textContent.includes('Correct.')));
});

// ---- every route renders without errors, at desktop and phone widths ----
// The routes come from the app's own chapter registry: every chapter that has sections.
// CHAPTERS=ch02,ch05 limits the sweep (useful while other chapters are being built).
const only = (process.env.CHAPTERS || '').split(',').filter(Boolean);
let built = [];
await step('chapter registry', async () => {
  built = await page.evaluate(async () => {
    const reg = await import('/src/chapters/registry.ts');
    const out = [];
    for (const id of reg.CHAPTER_IDS) {
      try {
        const ch = await reg.loadChapter(id);
        if (ch.sections.length) out.push([id, ch.sections.map((s) => s.id)]);
      } catch {
        out.push([id, ['start']]); // a chapter whose index does not load: its start route will say so
      }
    }
    return out;
  });
});
const routes = ['', 'review', ...built.filter(([id]) => !only.length || only.includes(id)).flatMap(([id, ss]) => ss.map((s) => `${id}/${s}`))];
console.log(`sweeping ${routes.length} routes in ${built.length} built chapters${only.length ? ` (limited to ${only.join(', ')})` : ''}`);

/** A renderer that crashed (out of memory on a long sweep) is replaced, so the sweep goes on. */
async function freshPage(width) {
  try {
    await page.close();
  } catch {
    /* already gone */
  }
  page = await browser.newPage();
  await page.evaluateOnNewDocument(() => {
    window.__PMPP_WRITTEN_ORDER__ = true;
  });
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push('console: ' + m.text());
  });
  puts = await stubProgress(page, { seed: seeded });
  await page.setViewport({ width, height: 900, deviceScaleFactor: 1 });
}
const gone = (e) => /Target closed|Session closed|crash|detached|Protocol error/i.test(String(e?.message ?? e));

for (const width of [1440, 390]) {
  await page.setViewport({ width, height: 900, deviceScaleFactor: 1 }).catch(() => freshPage(width));
  for (const route of routes) {
    const name = `route "${route || 'home'}" at ${width}px`;
    try {
      await goto(page, route);
    } catch (e) {
      const text = await page.$eval('.page', (el) => el.textContent.slice(0, 160)).catch(() => '');
      check(`${name}: loads`, false, text || String(e?.message ?? e).split('\n')[0]);
      if (gone(e) || page.isClosed()) await freshPage(width);
      continue;
    }
    try {
      const info = await page.evaluate(() => ({
        placeholder: document.querySelector('.page').textContent.includes('This section is being written'),
        overflow: document.documentElement.scrollWidth - window.innerWidth,
        h1: document.querySelector('.page h1')?.textContent,
      }));
      check(`${name}: has content, no sideways page scroll`, !info.placeholder && !!info.h1 && info.overflow <= 1, JSON.stringify(info));
    } catch (e) {
      check(`${name}: can be inspected`, false, String(e?.message ?? e).split('\n')[0]);
      if (gone(e) || page.isClosed()) await freshPage(width);
    }
  }
}

check('no console or page errors', errors.length === 0, errors.slice(0, 12).join(' | ') + (errors.length > 12 ? ` | and ${errors.length - 12} more` : ''));
await browser.close();
console.log(fail.length ? `\n${fail.length} check(s) failed` : '\nall checks passed');
process.exit(fail.length ? 1 : 0);
