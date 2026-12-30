"""The Illustrator copy of a figure: the shapes on one layer, the words as live text on another.

Canvas.save(..., ai=True) calls export(). It drives Adobe Illustrator with AppleScript, so it needs a Mac.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

APP = "com.adobe.illustrator"
SYMBOLS = dict(alpha="\u03b1", beta="\u03b2", gamma="\u03b3", delta="\u03b4", epsilon="\u03b5", theta="\u03b8",
               kappa="\u03ba", lambda_="\u03bb", mu="\u03bc", nu="\u03bd", pi="\u03c0", rho="\u03c1", sigma="\u03c3",
               tau="\u03c4", phi="\u03c6", chi="\u03c7", psi="\u03c8", omega="\u03c9", Delta="\u0394", Sigma="\u03a3",
               le="\u2264", leq="\u2264", ge="\u2265", geq="\u2265", times="\u00d7", pm="\u00b1", infty="\u221e",
               to="\u2192", rightarrow="\u2192", approx="\u2248", cdot="\u00b7", ell="\u2113")
FACES = dict(textbf="bold", mathbf="bold", textit="italic", emph="italic", mathit="italic")


def plain(s):
    """A LaTeX label as runs (text, face, shift) of plain text, for the live text of the .ai file and to guess widths.
    Unknown commands are dropped: the PDF is set by LaTeX and has the words as they should be."""
    runs = []

    def put(t, face, shift):
        if runs and runs[-1][1:] == (face, shift):
            runs[-1] = (runs[-1][0] + t, face, shift)
        else:
            runs.append((t, face, shift))

    def argument(u, i):
        if i < len(u) and u[i] == "{":
            depth = 0
            for j in range(i, len(u)):
                depth += {"{": 1, "}": -1}.get(u[j], 0)
                if not depth:
                    return u[i + 1:j], j + 1
        m = re.match(r"\\[a-zA-Z]+|.|$", u[i:])
        return m.group(), i + m.end()

    def walk(u, math, face, shift):
        i = 0
        while i < len(u):
            c, m = u[i], re.match(r"\\([a-zA-Z]+)\s*|\\(.)", u[i:])
            i += m.end() if m else 1
            name = m and (m.group(1) or m.group(2))
            if name in SYMBOLS or name == "lambda":
                put(SYMBOLS.get(name, "\u03bb"), "italic" if name[0].islower() and len(SYMBOLS.get(name, "x")) and
                    "\u03b1" <= SYMBOLS.get(name, "\u03bb") <= "\u03c9" else face, shift)
            elif name == "textsc":
                arg, i = argument(u, i)
                for ch in arg:
                    put(ch.upper(), face, shift if ch.isupper() or not ch.isalpha() else "small")
            elif name in FACES:
                arg, i = argument(u, i)
                walk(arg, False, FACES[name], shift)
            elif name in ("mathrm", "text", "textrm", "mbox", "operatorname", "textcolor", "texttt", "mathcal"):
                if name == "textcolor":
                    _, i = argument(u, i)
                arg, i = argument(u, i)
                walk(arg, False, None, shift)
            elif name == "fontsize":
                i = argument(u, argument(u, i)[1])[1]
            elif name and name in "%&#_$":
                put(name, face, shift)
            elif name and name in " ,;:~":
                put(" ", face, shift)
            elif name:
                pass
            elif c == "$":
                math = not math
            elif math and c in "_^":
                arg, i = argument(u, i)
                walk(arg, True, face, "sub" if c == "_" else "super")
            elif c in "{}" or (math and c == " "):
                pass
            elif u[i - 1:i + 1] == "--":
                put("\u2013", face, shift)
                i += 1
            else:
                put({"-": "\u2212" if math else "-", "~": " "}.get(c, c),
                    face or ("italic" if math and c.isalpha() else None), shift)

    walk(s, False, None, None)
    return runs


def full_color(pdf, out):
    """Copy a PDF with its images in plain RGB. matplotlib writes an image of few colors with a palette, and Illustrator
    shows such an image as one flat color."""
    import pymupdf
    doc = pymupdf.open(pdf)
    for xref, _, _, _, _, space, *_ in doc[0].get_images(full=True):
        if space == "Indexed":
            doc[0].replace_image(xref, pixmap=pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(doc, xref)))
    doc.save(out, garbage=3, deflate=True)


def export(art, words, out, size, font="TimesNewRomanPS"):
    """Write the .ai file. art: the PDF of the shapes. words: (x, y, latex, align, rotate, color) with y the baseline, or
    for a rotated word its middle."""
    if sys.platform != "darwin":
        raise RuntimeError(f"Illustrator is driven with AppleScript, which needs macOS. Open {art} by hand.")
    # Illustrator stalls on files in protected folders such as ~/Desktop, and writes the paths it reads into the files
    # it saves. A shared folder avoids the first and keeps user names out of the second.
    stage = Path(tempfile.mkdtemp(prefix="figaro-", dir="/Users/Shared"))
    try:
        full_color(art, stage / "art.pdf")
        items = [dict(x=x, y=y, runs=plain(s), align=a, rotate=r, color=c) for x, y, s, a, r, c in words]
        values = dict(WORDS=json.dumps(items), SIZE=str(size), FONT=json.dumps(font), STAGE=json.dumps(str(stage)))
        code = re.sub(r"\b(WORDS|SIZE|FONT|STAGE)\b", lambda m: values[m[1]], JSX)
        (stage / "make.jsx").write_text(code, encoding="utf-8")
        run = f'tell application id "{APP}" to do javascript (POSIX file "{stage / "make.jsx"}" as alias)'
        for _ in range(3):                                         # now and then Illustrator fails for no reason
            r = subprocess.run(["osascript", "-e", f"with timeout of 300 seconds\n{run}\nend timeout"],
                               capture_output=True, text=True)
            if r.stdout.strip() == "ok":
                break
        else:
            raise RuntimeError(f"Illustrator: {r.stdout.strip() or r.stderr.strip()}")
        # the file names the owner of the program, which an anonymous submission must not show
        data = (stage / "words.ai").read_bytes()
        Path(out).write_bytes(re.sub(rb"(%%For: \()([^)\r\n]*)(\))", lambda m: m[1] + b" " * len(m[2]) + m[3], data))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# Written for ExtendScript, an old JavaScript. It reads chained ternaries wrongly, so there are none, the anchor of a
# text frame can only be read, so frames are moved, and executeMenuCommand hangs behind the start window, so it is not used.
JSX = r"""
(function () {
  var doc = null;
  try {
    app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
    var words = WORDS, size = SIZE, font = FONT, stage = STAGE;
    doc = app.open(new File(stage + "/art.pdf"));
    doc.layers[0].name = "art";
    var layer = doc.layers.add(); layer.name = "words";
    var page = doc.artboards[0].artboardRect;
    function color(h) { var c = new RGBColor(); c.red = parseInt(h.substr(1, 2), 16);
      c.green = parseInt(h.substr(3, 2), 16); c.blue = parseInt(h.substr(5, 2), 16); return c; }
    var ends = { regular: ["", "MT", "-Regular", "-Roman"], bold: ["-Bold", "-BoldMT"],
                 italic: ["-Italic", "-ItalicMT", "-Oblique"] };
    function face(f) {
      var e = ends[f || "regular"];
      for (var n = 0; n < e.length; n++) { try { return app.textFonts.getByName(font + e[n]); } catch (x) {} }
      throw new Error("Illustrator has no font " + font + e[0]); }
    for (var i = 0; i < words.length; i++) {
      var w = words[i], all = "", k, j;
      for (k = 0; k < w.runs.length; k++) all += w.runs[k][0];
      var t = layer.textFrames.add(); t.contents = all;
      var a = t.textRange.characterAttributes; a.size = size; a.textFont = face(null); a.fillColor = color(w.color);
      var at = 0;
      for (k = 0; k < w.runs.length; k++) { var r = w.runs[k];
        if (r[1] || r[2]) for (j = at; j < at + r[0].length; j++) {
          var c = t.textRange.characters[j].characterAttributes;
          if (r[1]) c.textFont = face(r[1]);
          if (r[2] == "small") c.size = 0.8 * size;
          if (r[2] == "sub") { c.size = 0.73 * size; c.baselineShift = -0.17 * size; }
          if (r[2] == "super") { c.size = 0.73 * size; c.baselineShift = 0.33 * size; } }
        at += r[0].length; }
      var b = t.geometricBounds, x = page[0] + w.x, dx = x - b[0];
      if (w.align == "right") dx = x - b[2];
      if (w.align == "center") dx = x - (b[0] + b[2]) / 2;
      t.translate(dx, page[1] - w.y - t.anchor[1]);
      if (w.rotate) { t.rotate(90, true, true, true, true, Transformation.CENTER);
        b = t.geometricBounds;
        t.translate(x - b[0] - 0.12 * size, page[1] - w.y - (b[1] + b[3]) / 2); }
    }
    var o = new IllustratorSaveOptions(); o.pdfCompatible = true; o.embedICCProfile = false;
    doc.saveAs(new File(stage + "/words.ai"), o);
    doc.close(SaveOptions.DONOTSAVECHANGES);
    return "ok";
  } catch (e) {
    if (doc) doc.close(SaveOptions.DONOTSAVECHANGES);
    return "line " + e.line + ": " + e.message; }
})();
"""
