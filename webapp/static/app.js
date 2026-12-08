const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SAMPLES = {
  wire: ["Senate committee advances budget bill after negotiations",
    "WASHINGTON - A Senate committee voted on Tuesday to advance a budget bill after several days of negotiations between party leaders. The measure would fund federal agencies through the end of the fiscal year, according to a statement from the committee chairman. A spokesman for the minority leader said the party would review the final text before the full vote, which is expected next week. Lawmakers said talks on the remaining spending provisions would continue."],
  budget: ["Council approves revised city budget",
    "The city council approved a revised budget on Thursday after a public hearing. The plan allocates additional funding for road repairs and public transit while keeping the existing library schedule. Finance officials said the changes will take effect at the start of the next fiscal year. Council members said they will publish a progress report before the next review."],
  science: ["Researchers publish results of battery test",
    "A university research team has published results from a laboratory test of a battery design intended for grid storage. The report describes how the cells performed during repeated charge cycles and lists limitations that require further study. The researchers said independent testing and larger trials are needed before the design can be evaluated for commercial use."],
  sports: ["Home side earns late win in weekend match",
    "The home side scored in the final minutes to win its weekend match after a closely contested second half. The coach said the team adjusted its formation after the break, while the visiting manager praised the defensive effort. The league table will be updated after the remaining fixtures are played."],
  bait: ["YOU WON'T BELIEVE what they are hiding from you!!!",
    "SHARE this before they delete it!!! The mainstream media will never tell you the truth about what these corrupt elites just did. Wake up people, this is a total disgrace and everyone is going crazy online. Patriots are furious and the whole system is rigged against you. Tell everyone you know before it is too late, because they are coming for your freedom."],
  viral: ["A secret switch controls every traffic light, post claims",
    "A viral post claims that an unnamed group can control every traffic light in the country with a secret switch. It offers no documents, named sources or verifiable evidence, but urges readers to share the story immediately. Transportation officials have not confirmed the claim, and the post does not identify a location or provide details that could be independently checked."]
};
const words = s => (s.trim().match(/\S+/g) || []).length;
const pct = x => (Math.min(0.99, Math.max(0.01, x)) * 100).toFixed(1) + "%";

fetch("/api/health").then(r => r.json()).then(h => {
  const names = [h.lstm && "LSTM", h.baseline && "baseline", h.birnn && "BiRNN"].filter(Boolean).join(" + ");
  $("status").textContent = h.model_loaded ? "Ready: " + names : "No model loaded";
  $("status").className = "chip " + (h.model_loaded ? "ok" : "bad");
  $("demo").hidden = !h.demo;
  if (!h.model_loaded) $("result").innerHTML = `<p class="err">No trained model found. Stop the server and run <code>python app.py</code>.</p>`;
}).catch(() => { $("status").textContent = "Server offline"; $("status").className = "chip bad"; });

fetch("/api/metrics").then(r => r.ok ? r.json() : null).then(m => {
  if (!m) return;
  const cols = [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["roc_auc", "ROC-AUC"], ["mcc", "MCC"]];
  const rows = Object.entries(m.models).map(([n, v]) =>
    `<tr><td>${esc(n)}</td>${cols.map(([k]) => `<td>${v[k].toFixed(4)}</td>`).join("")}</tr>`).join("");
  $("perfbody").innerHTML = `<table><tr><th>Model</th>${cols.map(c => `<th>${c[1]}</th>`).join("")}</tr>${rows}</table>
    <p class="note">Trained on ${m.dataset.train} articles, tested on ${m.dataset.test} unseen ones. ISOT is easy, so high scores do not guarantee the same accuracy on other news sources.</p>`;
  $("perf").hidden = false;
});

$("text").addEventListener("input", () => $("count").textContent = words($("text").value) + " words");
$("clear").onclick = () => { $("title").value = $("text").value = ""; $("count").textContent = "0 words"; };
const sampleList = Object.values(SAMPLES);
let sampleIndex = -1;
$("sample").onclick = () => {
  sampleIndex = (sampleIndex + 1) % sampleList.length;
  [$("title").value, $("text").value] = sampleList[sampleIndex];
  $("text").dispatchEvent(new Event("input"));
  $("sample-status").textContent = `Sample ${sampleIndex + 1} of ${sampleList.length}`;
};

const chips = (list, cls) => list.length ? `<div class="chips ${cls}">${list.map(([w]) => `<span>${esc(w)}</span>`).join("")}</div>` : `<p class="note">None</p>`;

$("go").onclick = async () => {
  const out = $("result"), btn = $("go");
  btn.disabled = true; btn.textContent = "Analyzing...";
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: $("title").value, text: $("text").value }) });
    const d = await res.json();
    if (!res.ok) { out.innerHTML = `<p class="err"></p>`; out.firstChild.textContent = d.error; return; }
    const notes = [];
    if (d.words < 20) notes.push("Very short text. The models were trained on articles of 20+ words, so the score is less reliable.");
    if (d.unknown_rate > 0.15) notes.push("Many words are unfamiliar to the model, so the score is less reliable.");
    if (d.truncated) notes.push("Only the first 300 tokens were scored by the LSTM.");
    if (!d.agree) notes.push("The two models disagree. Treat this result as uncertain.");
    const rows = Object.entries(d.models).map(([n, m]) => {
      const fakeScore = Math.min(0.99, Math.max(0.01, m.p_fake));
      const realScore = 1 - fakeScore;
      const conf = m.label === "fake" ? fakeScore : realScore;
      return `<div class="mrow"><span>${esc(n)}</span><b class="${m.label}">${m.label === "fake" ? "Fake" : "Real"} ${pct(conf)}</b>
        <div class="bar"><i class="r" style="width:${realScore * 100}%"></i><i class="f" style="width:${fakeScore * 100}%"></i></div></div>`;
    }).join("");
    const why = d.top_fake ? `<h3>Words pushing toward fake</h3>${chips(d.top_fake, "fake")}<h3>Words pushing toward real</h3>${chips(d.top_real, "real")}` : "";
    const fakeScore = Math.min(0.99, Math.max(0.01, d.p_fake));
    const realScore = 1 - fakeScore;
    out.innerHTML = `
      <div class="stamp ${d.label}">${d.label === "fake" ? "Likely fake" : "Likely real"}</div>
      <div class="bar" role="img" aria-label="Model score: real ${pct(realScore)}, fake ${pct(fakeScore)}">
        <i class="r" style="width:${realScore * 100}%"></i><i class="f" style="width:${fakeScore * 100}%"></i></div>
      <div class="legend"><span>Real ${pct(realScore)}</span><span>Fake ${pct(fakeScore)}</span></div>
      ${rows}${why}
      <dl><dt>Words</dt><dd>${d.words}</dd><dt>Verdict from</dt><dd>${esc(d.primary)}</dd></dl>
      <p class="note">Model scores are estimates, not certainty or a fact-check.</p>
      ${notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}`;
  } catch { out.innerHTML = `<p class="err">Could not reach the server. Is python app.py running?</p>`; }
  finally { btn.disabled = false; btn.textContent = "Analyze article"; }
};
