// Renders README.md from the page's own folder into #content.
// The Markdown file is the single source of the exercise text: GitHub shows
// it when browsing the repo, and this script shows it on the site.
(() => {
  const target = document.getElementById("content");
  fetch("README.md", { cache: "no-cache" })
    .then((r) => {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.text();
    })
    .then((md) => {
      target.innerHTML = marked.parse(md);
      const h1 = target.querySelector("h1");
      if (h1) document.title = h1.textContent + " · LLM the Hard Way";
      // Open links to other sites in a new tab, so learners keep their place.
      target.querySelectorAll("a[href^='http']").forEach((a) => {
        a.target = "_blank";
        a.rel = "noopener";
      });
    })
    .catch((e) => {
      target.innerHTML = '<p class="error"></p>';
      target.firstChild.textContent = "Could not load the exercise: " + e.message;
    });
})();
