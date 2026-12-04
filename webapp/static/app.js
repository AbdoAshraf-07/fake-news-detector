const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SAMPLES = {
  wire: ["Senate committee advances budget bill after negotiations",
    "WASHINGTON - A Senate committee voted on Tuesday to advance a budget bill after several days of negotiations between party leaders. The measure would fund federal agencies through the end of the fiscal year, according to a statement from the committee chairman. A spokesman for the minority leader said the party would review the final text before the full vote, which is expected next week. Lawmakers said talks on the remaining spending provisions would continue."],
  bait: ["YOU WON'T BELIEVE what they are hiding from you!!!",
    "SHARE this before they delete it!!! The mainstream media will never tell you the truth about what these corrupt elites just did. Wake up people, this is a total disgrace and everyone is going crazy online. Patriots are furious and the whole system is rigged against you. Tell everyone you know before it is too late, because they are coming for your freedom."]
};
const words = s => (s.trim().match(/\S+/g) || []).length;
const pct = x => (x * 100).toFixed(1) + "%";

fetch("/api/health").then(r => r.json()).then(h => {
  const names = [h.lstm && "LSTM", h.baseline && "baseline"].filter(Boolean).join(" + ");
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
document.querySelectorAll("[data-s]").forEach(b => b.onclick = () => {
  [$("title").value, $("text").value] = SAMPLES[b.dataset.s]; $("text").dispatchEvent(new Event("input"));
});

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
      const conf = m.label === "fake" ? m.p_fake : 1 - m.p_fake;
      return `<div class="mrow"><span>${esc(n)}</span><b class="${m.label}">${m.label === "fake" ? "Fake" : "Real"} ${pct(conf)}</b>
        <div class="bar"><i class="r" style="width:${(1 - m.p_fake) * 100}%"></i><i class="f" style="width:${m.p_fake * 100}%"></i></div></div>`;
    }).join("");
    const why = d.top_fake ? `<h3>Words pushing toward fake</h3>${chips(d.top_fake, "fake")}<h3>Words pushing toward real</h3>${chips(d.top_real, "real")}` : "";
    out.innerHTML = `
      <div class="stamp ${d.label}">${d.label === "fake" ? "Likely fake" : "Likely real"}</div>
      <div class="bar" role="img" aria-label="Real ${pct(d.p_real)}, fake ${pct(d.p_fake)}">
        <i class="r" style="width:${d.p_real * 100}%"></i><i class="f" style="width:${d.p_fake * 100}%"></i></div>
      <div class="legend"><span>Real ${pct(d.p_real)}</span><span>Fake ${pct(d.p_fake)}</span></div>
      ${rows}${why}
      <dl><dt>Words</dt><dd>${d.words}</dd><dt>Verdict from</dt><dd>${esc(d.primary)}</dd></dl>
      ${notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}`;
  } catch { out.innerHTML = `<p class="err">Could not reach the server. Is python app.py running?</p>`; }
  finally { btn.disabled = false; btn.textContent = "Analyze article"; }
};
