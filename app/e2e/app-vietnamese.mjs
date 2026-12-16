// Check all lesson routes with isolated progress, including the language switch after a graded answer.
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { vietnameseSections } from '../src/chapters/vietnamese.ts';
import { answerQuestion, goto, open } from './browser.mjs';

const { browser, page, errors, puts } = await open({ progress: true });
try {
  await page.evaluateOnNewDocument(() => localStorage.setItem('pmpp-language', 'vi'));
  await goto(page, 'ch01/start');
  const guides = new Set();
  for (const [id, { title }] of Object.entries(vietnameseSections)) {
    await page.evaluate((key) => { location.hash = '#/' + key; }, id);
    await page.waitForFunction((expected) =>
      document.querySelector('article.page[data-ready] h1')?.textContent === expected, {}, title);
    const result = await page.evaluate(() => ({
      fallback: !!document.querySelector('article .prose[lang=en], article h1[lang=en], article .lede[lang=en]'),
      text: document.querySelector('article .prose').innerText.trim().length,
      guides: [...document.querySelectorAll('.prose a[href*="README.vi.md"]')].map((a) => new URL(a.href).searchParams.get('path')),
    }));
    assert.equal(result.fallback, false, id);
    assert.ok(result.text > 0, id);
    result.guides.forEach((path) => guides.add(path));
  }
  console.log('ok  Vietnamese lessons loaded:', Object.keys(vietnameseSections).length);

  const paths = readdirSync(new URL('../../labs/', import.meta.url), { recursive: true });
  const expected = paths.filter((p) => /^[^/]+\/lab\d[^/]*\/README\.md$/.test(p)).map((p) => p.replace('README.md', 'README.vi.md'));
  assert.deepEqual(guides, new Set(expected));
  for (const path of expected) assert.ok(paths.includes(path), path);
  console.log('ok  Vietnamese lab guides linked:', guides.size);

  await goto(page, 'x3/wrap');
  const question = 'x3/wrap/q-permute-row';
  assert.equal((await answerQuestion(page, question, 73)).correct, true);
  await page.$eval('.page footer button', (button) => button.click());
  for (const language of ['en', 'vi']) {
    await page.select('.language-choice', language);
    await page.waitForFunction((score) => document.querySelector('article[data-ready] .prose')?.innerText.includes(score),
      {}, language === 'vi' ? '1 trong 1' : '1 of 1');
    assert.match(await page.$eval('.page footer button', (el) => el.innerText), language === 'vi' ? /Đã hoàn thành/ : /Marked done/);
  }
  await new Promise((resolve) => setTimeout(resolve, 750));
  assert.equal(puts.at(-1).sections['x3/wrap'].done, true);
  assert.equal(puts.at(-1).answers[question].correct, true);
  assert.deepEqual(errors, []);
  console.log('ok  Changing language preserves completion and answers');
} finally {
  await browser.close();
}
