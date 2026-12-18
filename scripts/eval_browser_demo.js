// Recall@5 of the browser demo (docs/index.html) on the 100 test questions.
// 1. cp data/questions.jsonl docs/_q.jsonl && python -m http.server 8765 --bind 127.0.0.1 --directory docs
// 2. Open http://127.0.0.1:8765/, wait for "Ready", paste this into the browser console.
// 3. Delete docs/_q.jsonl afterwards (the test set is not part of the published demo).
(async () => {
  const qs = (await (await fetch("/_q.jsonl")).text()).trim().split("\n").map(JSON.parse);
  let hits = 0;
  const t0 = performance.now();
  for (const q of qs) {
    const ids = await window.paperpilot.search(q.question);
    if (ids.some((id) => { const c = window.paperpilot.chunk(id); return c.f === q.file && q.pages.includes(c.p); })) hits++;
  }
  console.log({ n: qs.length, "recall@5": hits / qs.length, ms_per_query: Math.round((performance.now() - t0) / qs.length) });
})();
