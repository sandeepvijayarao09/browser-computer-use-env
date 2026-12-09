// Builds a text accessibility tree of the elements currently inside the viewport.
// Every included element gets a stable `data-bid` (assigned once, in DOM order of first sight),
// so the same action sequence always yields the same ids. Elements outside the viewport are
// omitted: the agent has to scroll to see them, like a person looking at a screen.
() => {
  if (window.__bidCounter === undefined) window.__bidCounter = 0;
  const vw = window.innerWidth, vh = window.innerHeight;
  const INTERACTIVE = new Set(["A", "BUTTON", "INPUT", "SELECT", "TEXTAREA"]);
  const HEADINGS = new Set(["H1", "H2", "H3", "H4", "H5", "H6"]);
  const roleOf = (el) => {
    const r = el.getAttribute("role");
    if (r) return r;
    const t = el.tagName;
    if (t === "BUTTON") return "button";
    if (t === "A") return "link";
    if (t === "SELECT") return "combobox";
    if (t === "TEXTAREA") return "textbox";
    if (t === "INPUT") {
      const ty = (el.getAttribute("type") || "text").toLowerCase();
      if (ty === "checkbox") return "checkbox";
      if (ty === "radio") return "radio";
      if (ty === "submit" || ty === "button") return "button";
      return "textbox";
    }
    if (HEADINGS.has(t)) return "heading";
    if (t === "LI") return "listitem";
    if (t === "TD" || t === "TH") return "cell";
    return "text";
  };
  const directText = (el) => {
    let s = "";
    for (const n of el.childNodes) if (n.nodeType === 3) s += n.textContent;
    return s.replace(/\s+/g, " ").trim();
  };
  const nameOf = (el, role) => {
    const aria = el.getAttribute("aria-label");
    if (aria) return aria;
    if (el.labels && el.labels.length) {
      const c = el.labels[0].cloneNode(true);
      c.querySelectorAll("input,select,textarea,button").forEach((x) => x.remove());
      return c.textContent.replace(/\s+/g, " ").trim();
    }
    if (role === "textbox" && el.placeholder) return el.placeholder;
    if (role === "button" || role === "link" || role === "heading" || role === "cell" || role === "tab")
      return (el.innerText || el.value || "").replace(/\s+/g, " ").trim().slice(0, 100);
    return directText(el).slice(0, 160);
  };
  const visible = (el) => {
    const st = getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || st.opacity === "0") return false;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return false;
    return r.bottom > 0 && r.right > 0 && r.top < vh && r.left < vw;
  };
  const lines = [];
  const walk = (el, depth) => {
    for (const child of el.children) {
      if (child.tagName === "SCRIPT" || child.tagName === "STYLE" || child.tagName === "OPTION") continue;
      const st = getComputedStyle(child);
      if (st.display === "none" || st.visibility === "hidden") continue;
      const role = roleOf(child);
      const interactive = INTERACTIVE.has(child.tagName) || child.hasAttribute("role");
      const txt = directText(child);
      let include = visible(child) && (interactive || HEADINGS.has(child.tagName) || txt.length > 0);
      let d = depth;
      if (include) {
        if (!child.hasAttribute("data-bid")) child.setAttribute("data-bid", String(window.__bidCounter++));
        const name = nameOf(child, role);
        let line = "  ".repeat(depth) + "[" + child.getAttribute("data-bid") + "] " + role;
        if (name) line += ' "' + name.replace(/"/g, "'") + '"';
        if (role === "textbox") line += ' value="' + (child.value || "").replace(/"/g, "'") + '"';
        if (role === "checkbox" || role === "radio") line += child.checked ? " checked" : " unchecked";
        if (child.tagName === "SELECT") {
          const opts = Array.from(child.options).map((o) => o.text);
          line += ' selected="' + (child.selectedOptions[0] ? child.selectedOptions[0].text : "") + '"';
          line += " options=[" + opts.map((o) => '"' + o + '"').join(", ") + "]";
        }
        if (child.disabled) line += " disabled";
        lines.push(line);
        d = depth + 1;
      }
      if (!INTERACTIVE.has(child.tagName) || child.tagName === "A") walk(child, d);
    }
  };
  walk(document.body, 0);
  const sy = Math.round(window.scrollY);
  const maxY = Math.max(0, document.documentElement.scrollHeight - vh);
  return { tree: lines.join("\n"), scrollY: sy, maxScrollY: maxY };
}
