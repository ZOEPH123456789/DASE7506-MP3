# Building the English report

`report.tex` is the English LaTeX source for the root `report.pdf`.

Compile twice with XeLaTeX, or use Tectonic (which performs the required passes):

```bash
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
# Alternative:
tectonic report.tex
```

Initial TeX package provisioning may require network access. It is separate from model inference. The report uses standard Latin Modern fonts and does not depend on Windows Chinese fonts.

The complete test result is the measured Windows CPU result, 181/240. Linux evidence is explicitly limited to three validation questions; no full Linux test score is claimed.
