// Load pinned MathJax 3.2.2 on MkDocs pages containing Arithmatex math expressions.
// Standalone interactive labs under docs/labs/ remain 100% zero-CDN and never load this file.
(() => {
  if (!document.querySelector(".arithmatex")) return;
  if (document.querySelector('script[src*="tex-mml-chtml.js"]')) return;

  window.MathJax = {
    tex: {
      packages: { "[-]": ["noundefined", "noerrors"] },
      inlineMath: [["\\(", "\\)"]],
      displayMath: [["\\[", "\\]"]],
      processEscapes: true,
      tags: "none",
    },
    options: {
      ignoreHtmlClass: ".*",
      processHtmlClass: "arithmatex",
    },
  };

  const script = document.createElement("script");
  script.src = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js";
  script.defer = true;
  script.crossOrigin = "anonymous";
  script.referrerPolicy = "no-referrer";
  document.head.appendChild(script);
})();
