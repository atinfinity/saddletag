// 数式（$...$、$$...$$）を MathJax で描く。pymdownx.arithmatex（generic）が \( \) と \[ \] で包んだものだけを対象にする。
// 書き方は https://zensical.org/docs/authoring/math/ に合わせている。
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// navigation.instant でページを切り替えたときも描き直す
document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
