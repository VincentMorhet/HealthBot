// Assistant santé (prototype interne) : appel de /api/question et rendu de la réponse, des sources et de la chaîne RAG.
"use strict";
const $ = (s) => document.querySelector(s);
const form = $("#formulaire"), q = $("#q"), btn = $("#envoyer");

function esc(t) {
  return String(t ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function inline(t) {   // texte déjà échappé : gras et italique Markdown
  return t.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");
}
// Rendu Markdown réduit et sûr (tout est échappé d'abord) : titres « **Titre** : », listes, tableaux, paragraphes.
function rendre(md) {
  const L = esc(md).split(/\r?\n/), out = [];
  let liste = null, para = [], table = [];
  const fermer = () => {
    if (para.length) { out.push("<p>" + inline(para.join(" ")) + "</p>"); para = []; }
    if (liste) { out.push(`</${liste}>`); liste = null; }
    if (table.length) {
      const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      const [h, ...b] = table.filter((r) => !/^\s*\|?[\s:|-]+\|?\s*$/.test(r));   // lignes de séparation retirées
      if (h) {
        out.push("<table><thead><tr>" + cells(h).map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>"
          + b.map((r) => "<tr>" + cells(r).map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody></table>");
      }
      table = [];
    }
  };
  for (const brut of L) {
    const l = brut.trim();
    if (!l) { fermer(); continue; }
    if (l.startsWith("|")) { if (para.length || liste) { const t = table; table = []; fermer(); table = t; } table.push(l); continue; }
    if (table.length) fermer();
    const titre = l.match(/^(?:#{1,4}\s*)?\*\*([^*]{2,80})\*\*\s*:?\s*(.*)$/);
    if (titre && !liste && /^[A-ZÀ-Ý]/.test(titre[1])) {
      fermer(); out.push(`<h3>${titre[1].replace(/\s*:$/, "")}</h3>`);
      if (titre[2]) para.push(titre[2]);
      continue;
    }
    const h = l.match(/^#{1,4}\s+(.*)$/);
    if (h) { fermer(); out.push(`<h3>${inline(h[1])}</h3>`); continue; }
    const ul = l.match(/^[-*•]\s+(.*)$/), ol = l.match(/^\d+[.)]\s+(.*)$/);
    if (ul || ol) {
      const t = ul ? "ul" : "ol";
      if (para.length) { out.push("<p>" + inline(para.join(" ")) + "</p>"); para = []; }
      if (liste !== t) { if (liste) out.push(`</${liste}>`); out.push(`<${t}>`); liste = t; }
      out.push("<li>" + inline((ul || ol)[1]) + "</li>");
      continue;
    }
    if (liste) { out.push(`</${liste}>`); liste = null; }
    para.push(l);
  }
  fermer();
  return out.join("\n");
}

const NIVEAUX = { N1: "Urgence vitale", N2: "Urgences", N3: "Sous 24 h", N4: "Rendez-vous", N5: "Autosoins", NA: "Information" };

function afficher(r) {
  const o = $("#orientation");
  o.className = "orientation " + (r.orientation || "");
  o.innerHTML = r.orientation
    ? `<span class="niv">${esc(NIVEAUX[r.orientation] || r.orientation)}</span><span>${esc(r.libelle)}</span>`
    : `<span class="niv">Orientation</span><span>Voir la réponse ci-dessous</span>`;
  $("#reponse").innerHTML = rendre(r.reponse || "Aucune réponse.");
  $("#nb-sources").textContent = r.sources.length;
  $("#sources").innerHTML = r.sources.map((s) => `
    <li><div class="src-titre">${s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.titre)}</a>` : esc(s.titre)}</div>
      <div class="src-meta">${esc(s.source)}${s.date ? " · " + esc(s.date) : ""}${s.statut ? " · " + esc(s.statut) : ""}${s.section && s.section !== s.titre ? " · " + esc(s.section) : ""}</div>
      <div class="src-extrait">${esc(s.extrait)}${s.extrait.length >= 700 ? "…" : ""}</div></li>`).join("");
  const rq = r.recherches.map((x, i) => `<div class="req"><strong>Recherche ${i + 1}${x.auto ? " (faite d'office avec la question)" : " (demandée par le modèle)"}</strong> :
    « ${esc(x.requete.length > 160 ? x.requete.slice(0, 160) + "…" : x.requete)} »${x.reecriture ? ` ; réécrite en requête médicale : « ${esc(x.reecriture)} »` : ""} ; source : ${esc(x.source)} ; ${x.n} extraits</div>`).join("");
  $("#capot").innerHTML = `<dl>
      <dt>Modèle</dt><dd>${esc(r.modele)} (Qwen3.6-35B-A3B affiné, servi par vLLM)</dd>
      <dt>Durée</dt><dd>${r.duree_s} s</dd>
      <dt>Appels du modèle</dt><dd>${r.appels_modele}</dd>
      <dt>Tokens</dt><dd>${r.tokens.prompt_tokens} en entrée, ${r.tokens.completion_tokens} en sortie</dd>
      <dt>Extraits fournis</dt><dd>${r.sources.length}</dd>
    </dl>${rq}`;
  $("#resultat").hidden = false;
  $("#resultat").scrollIntoView({ behavior: "smooth", block: "start" });
}

let minuteur = null;
function attente(on) {
  $("#attente").hidden = !on;
  btn.disabled = on;
  btn.textContent = on ? "Recherche en cours…" : "Poser ma question";
  clearInterval(minuteur);
  const E = [...document.querySelectorAll(".etape")];
  E.forEach((e) => e.classList.remove("active", "faite"));
  if (!on) return;
  let i = 0; E[0].classList.add("active");
  minuteur = setInterval(() => {   // indicatif : la recherche prend 1 à 2 s, la rédaction l'essentiel du temps
    if (i < E.length - 1) { E[i].classList.replace("active", "faite"); i += 1; E[i].classList.add("active"); }
  }, 2500);
}

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const question = q.value.trim();
  if (!question) return;
  $("#erreur").hidden = true; $("#resultat").hidden = true;
  attente(true);
  try {
    const rep = await fetch("/api/question", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }) });
    const r = await rep.json();
    if (!rep.ok) throw new Error(r.erreur || "Erreur " + rep.status);
    afficher(r);
  } catch (e) {
    $("#erreur").textContent = e.message || "Erreur inattendue.";
    $("#erreur").hidden = false;
  } finally {
    attente(false);
  }
});
q.addEventListener("input", () => { $("#compteur").textContent = `${q.value.length} / 2000`; });
q.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) form.requestSubmit(); });
document.querySelectorAll(".puce").forEach((b) => b.addEventListener("click", () => {
  q.value = b.textContent.trim(); q.dispatchEvent(new Event("input")); q.focus();
}));

async function etat() {
  const el = $("#etat");
  try {
    const r = await (await fetch("/api/etat")).json();
    el.className = "etat " + (r.pret ? "pret" : "ko");
    el.querySelector("span").textContent = r.pret ? "Modèle prêt" : "Modèle indisponible";
    $("#nb-passages").textContent = r.passages.toLocaleString("fr-FR");
    $("#nb-extraits").textContent = r.extraits;
    $("#pied-tech").textContent = `Modèle ${r.modele} · ${r.documents.toLocaleString("fr-FR")} documents, `
      + `${r.passages.toLocaleString("fr-FR")} passages · ${r.extraits} extraits par recherche (${r.par_document} par document au plus)`
      + (r.duree_mediane_s ? ` · ${r.duree_mediane_s} s par réponse en médiane` : "");
  } catch {
    el.className = "etat ko"; el.querySelector("span").textContent = "Serveur injoignable";
  }
}
etat();
setInterval(etat, 20000);
