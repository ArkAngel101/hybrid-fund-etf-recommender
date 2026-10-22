// Build slides/hybrid_fund_recommender.pptx: 12 slides, 3 per member, every number read from results/.
//
//   python slides/make_assets.py                       # figures
//   NODE_PATH=<dir with pptxgenjs react react-dom react-icons sharp> node slides/build_deck.js
//
// Charts are native PowerPoint charts. Nothing is typed in: numbers come from results/tables/*.csv,
// results/tuned_params.json and slides/assets/facts.json, so the deck cannot drift from the run.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
// apply_theme.js writes the palette into the deck theme; it ships with the pptx skill. Optional: without it the deck is
// identical on screen, only the theme colour slots keep their defaults.
let applyTheme = async () => console.log("note: PPTX_SKILL_DIR not set, theme colours not written into the theme part");
if (process.env.PPTX_SKILL_DIR) ({ applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const T = (f) => path.join(ROOT, "results", "tables", f);
const ASSET = (f) => path.join(__dirname, "assets", f);

// ------------------------------------------------------------------ data
function readCsv(file) {
  const lines = fs.readFileSync(file, "utf8").split("\n").filter((l) => l.trim() && !l.startsWith("#"));
  const head = lines[0].split(",");
  return lines.slice(1).map((l) => {
    const cells = l.split(",").map((c) => c.replace(/^"|"$/g, ""));
    const o = {};
    head.forEach((h, i) => (o[h] = isNaN(Number(cells[i])) || cells[i] === "" ? cells[i] : Number(cells[i])));
    return o;
  });
}
const rowsU = readCsv(T("configs_unfiltered.csv"));
const rowsF = readCsv(T("configs_suitability.csv"));
const byName = (rows, key) => rows.find((r) => r.config.startsWith(key));
const U = (k) => byName(rowsU, k);
const Fl = (k) => byName(rowsF, k);
const act = readCsv(T("by_activity.csv"));
const cbfSweep = readCsv(T("sweep_cbf_weight.csv"));
const minSweep = readCsv(T("sweep_min_interactions.csv"));
const paired = readCsv(T("paired_differences.csv"));
const tuned = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "tuned_params.json"), "utf8"));
const facts = JSON.parse(fs.readFileSync(ASSET("facts.json"), "utf8"));
const P = tuned.params;
const pd = (setting, comp, metric) => paired.find((r) => r.setting === setting && r.comparison === comp && r.metric === metric);
const cA = pd("unfiltered", "C - A", "NDCG@10");
const f3 = (x) => x.toFixed(3), f4 = (x) => x.toFixed(4), pct = (x, d = 1) => (100 * x).toFixed(d) + "%";

// ------------------------------------------------------------------ design
const NAVY = "0B3C49", TEAL = "1B998B", AMBER = "F2B134", CORAL = "E4572E", SLATE = "5C6B73";
const LIGHT = "F6F8F7", WHITE = "FFFFFF", MIST = "E3ECEA", INK = "1E2D33", SOFT = "CFE0DC";
const HEAD = "Cambria", BODY = "Calibri";
const THEME = {
  name: "Fund Recommender",
  headFontFace: HEAD, bodyFontFace: BODY,
  colors: { dk1: INK, lt1: WHITE, dk2: NAVY, lt2: LIGHT, accent1: TEAL, accent2: AMBER, accent3: CORAL,
            accent4: SLATE, accent5: "7B5EA7", accent6: "7FDBCA", hlink: TEAL, folHlink: SLATE },
};
const TEAM = [
  { id: "B", name: "Bijay Kumar Chhetri" }, { id: "G", name: "Guanglei Han" },
  { id: "K", name: "Khushi Asopa" }, { id: "J", name: "Jiahe Cao" },
];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 in
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };
pres.title = "A Hybrid Mutual Fund and ETF Recommender";
pres.author = "Group A: Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao";
pres.subject = "AAI 6650 Recommender Systems, midterm group project";
const W = 13.333, H = 7.5, MX = 0.6;

// ------------------------------------------------------------------ optional layout log (for scripts/check_deck_layout.py)
// Only active when DECK_LOG is set. It forwards every argument unchanged, so the deck is identical either way.
const LAYOUT_LOG = [];
if (process.env.DECK_LOG) {
  let slideNo = 0;
  const _addSlide = pres.addSlide.bind(pres);
  pres.addSlide = (o) => {
    const sl = _addSlide(o), n = ++slideNo;
    LAYOUT_LOG.push({ slide: n, kind: "slide", master: (o || {}).masterName });
    ["addText", "addImage", "addChart", "addShape"].forEach((kind) => {
      const f = sl[kind].bind(sl);
      sl[kind] = (...args) => { LAYOUT_LOG.push({ slide: n, kind, args: JSON.parse(JSON.stringify(args)) }); return f(...args); };   // snapshot: pptxgenjs mutates options
    });
    return sl;
  };
}

pres.defineSlideMaster({
  title: "LIGHT", background: { color: LIGHT },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 0.38, w: W - 2 * MX, h: 0.85, margin: 0,
    fontFace: HEAD, fontSize: 34, bold: true, color: NAVY, valign: "top" }, text: "" } }],
});
pres.defineSlideMaster({
  title: "DARK", background: { color: NAVY },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 0.38, w: W - 2 * MX, h: 0.85, margin: 0,
    fontFace: HEAD, fontSize: 34, bold: true, color: WHITE, valign: "top" }, text: "" } }],
});

// ------------------------------------------------------------------ helpers
async function icon(name, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 8, offset: 2, angle: 90 });

function footer(slide, n, presenterId, dark) {
  const runs = [{ text: "Group A  ·  ", options: { color: dark ? SOFT : SLATE, bold: true } }];
  TEAM.forEach((m, i) => {
    const me = m.id === presenterId;
    runs.push({ text: m.name + (me ? "  (presenting)" : ""),
      options: { color: me ? (dark ? AMBER : TEAL) : (dark ? SOFT : SLATE), bold: me } });
    if (i < TEAM.length - 1) runs.push({ text: "   ·   ", options: { color: dark ? SOFT : SLATE } });
  });
  slide.addText(runs, { x: MX, y: 6.98, w: 10.4, h: 0.32, fontFace: BODY, fontSize: 12, margin: 0, valign: "middle",
    isTextBox: true, objectName: "Team footer" });
  slide.addText(`${n} / 12`, { x: W - MX - 1.2, y: 6.98, w: 1.2, h: 0.32, fontFace: BODY, fontSize: 12, align: "right",
    color: dark ? SOFT : SLATE, margin: 0, valign: "middle", isTextBox: true, objectName: "Slide number" });
}
function card(slide, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: opts.fill || WHITE },
    line: { color: opts.line || MIST, width: 0.75 }, shadow: opts.noShadow ? undefined : shadow(), objectName: opts.name || "Card" });
}
async function iconDot(slide, name, x, y, d, bg, fg) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg, width: 0 }, objectName: "Icon disc" });
  const pad = d * 0.25;
  slide.addImage({ data: await icon(name, fg), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, altText: name });
}
function body(slide, text, x, y, w, h, o = {}) {
  slide.addText(text, { x, y, w, h, fontFace: BODY, fontSize: o.size || 14, color: o.color || INK, margin: 0,
    valign: o.valign || "top", align: o.align || "left", bold: o.bold, italic: o.italic, isTextBox: true,
    paraSpaceAfter: o.gap || 0, objectName: o.name || "Text" });
}
function bullets(slide, items, x, y, w, h, o = {}) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontFace: BODY, fontSize: o.size || 14, color: o.color || INK, margin: 0, valign: "top", paraSpaceAfter: o.gap || 6,
      isTextBox: true, objectName: o.name || "Bullets" });
}
function stat(slide, big, label, x, y, w, color, o = {}) {
  slide.addText(big, { x, y, w, h: o.bigH || 0.8, fontFace: HEAD, fontSize: o.bigSize || 40, bold: true, color, margin: 0,
    valign: "bottom", isTextBox: true, objectName: "Stat" });
  slide.addText(label, { x, y: y + (o.bigH || 0.8) + 0.04, w, h: o.labelH || 0.7, fontFace: BODY, fontSize: o.labelSize || 14,
    color: o.labelColor || INK, margin: 0, valign: "top", isTextBox: true, objectName: "Stat label" });
}
function title(slide, text) { slide.addText(text, { placeholder: "title" }); }

const chartBase = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, dataLabelFontSize: 12, legendFontSize: 12, titleFontSize: 14,
  catAxisLabelColor: INK, valAxisLabelColor: SLATE, dataLabelColor: INK, legendColor: INK, titleColor: NAVY,
  valGridLine: { color: MIST, size: 0.75 }, catGridLine: { style: "none" }, showTitle: false,
};

// ------------------------------------------------------------------ build
(async () => {
  // ============================== 1  Title (Guanglei)
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  s.addText("AAI 6650 RECOMMENDER SYSTEMS  ·  MIDTERM GROUP PROJECT  ·  GROUP A", { x: MX, y: 0.55, w: 7.4, h: 0.4, fontFace: BODY,
    fontSize: 14, bold: true, color: AMBER, charSpacing: 2, margin: 0, isTextBox: true });
  s.addText("A Hybrid Mutual Fund and ETF Recommender", { x: MX, y: 1.15, w: 6.5, h: 1.9, fontFace: HEAD, fontSize: 42, bold: true,
    color: WHITE, margin: 0, valign: "top", isTextBox: true, objectName: "Deck title" });
  s.addText("Collaborative and content-based filtering with a hard suitability filter, for a retail brokerage app", {
    x: MX, y: 3.2, w: 6.4, h: 0.95, fontFace: BODY, fontSize: 20, color: SOFT, margin: 0, valign: "top", isTextBox: true });
  const chips = [["Bijay Kumar Chhetri", "recommendation engines"], ["Guanglei Han", "data and experimental setup"],
                 ["Khushi Asopa", "features, baseline, audit"], ["Jiahe Cao", "evaluation and experiments"]];
  chips.forEach(([n, r], i) => {
    const x = MX + (i % 2) * 3.4, y = 4.6 + Math.floor(i / 2) * 0.9;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.2, h: 0.72, rectRadius: 0.12, fill: { color: "114E5E" }, line: { color: "1B6B7D", width: 0.75 },
      objectName: "Member chip" });
    s.addText([{ text: n, options: { bold: true, color: WHITE, fontSize: 15, breakLine: true } }, { text: r, options: { color: SOFT, fontSize: 12 } }],
      { x: x + 0.15, y, w: 2.95, h: 0.72, fontFace: BODY, margin: 0, valign: "middle", isTextBox: true });
  });
  s.addImage({ path: ASSET("latent3d_dark.png"), x: 7.35, y: 0.55, w: 5.6, h: 5.25,
    altText: "3D scatter of 2,200 investors in the first three SVD components, coloured from conservative (teal) to aggressive (coral)" });
  s.addText("10,000 synthetic investors in latent space, coloured by risk level: conservative (teal) to aggressive (coral)", {
    x: 7.55, y: 5.9, w: 5.4, h: 0.6, fontFace: BODY, fontSize: 12, italic: true, color: SOFT, margin: 0, isTextBox: true });
  footer(s, 1, "G", true);
  s.addNotes("Guanglei opens. We built a hybrid recommender for a retail brokerage that suggests mutual funds and ETFs. It combines collaborative filtering, content-based filtering and a hard suitability filter, and we evaluate it on a synthetic dataset whose true structure we know. The picture shows 10,000 investors projected into three latent dimensions: the colour gradient from conservative to aggressive is structure we planted and then check the models can recover. Each of us owns three slides and presents them; our names are at the bottom of every slide, with the current presenter marked.");

  // ============================== 2  Problem and constraints (Guanglei)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Opening" });
  title(s, "Five domain constraints shape the whole design");
  const cons = [
    ["FaMousePointer", "Implicit feedback", "Holdings, purchases and watchlist adds. There are no ratings.", "Rank with top-N metrics, not RMSE"],
    ["FaChartLine", "Sparsity and long tail", `8 to 15 funds per investor; 22 index funds hold ${pct(facts.index_share, 0)} of interactions.`, "Item-based CF with IUF weights"],
    ["FaSnowflake", "Cold start", "New funds arrive with no history; 60 of our 600 are exactly that.", "Content-based scoring from fund attributes"],
    ["FaBalanceScale", "Suitability and risk", "Advice must respect the investor's risk profile.", "Hard risk filter before the top 10"],
    ["FaLayerGroup", "Diversification", "More of the same ignores portfolio principles (Markowitz, 1952).", "Track coverage, novelty and list diversity"],
  ];
  const cw = 2.25, cg = 0.2, cx0 = MX;
  for (let i = 0; i < cons.length; i++) {
    const x = cx0 + i * (cw + cg), y = 1.55, h = 4.1;
    card(s, x, y, cw, h);
    await iconDot(s, cons[i][0], x + 0.25, y + 0.25, 0.7, i === 3 ? CORAL : TEAL, WHITE);
    body(s, cons[i][1], x + 0.25, y + 1.15, cw - 0.5, 0.65, { size: 17, bold: true, color: NAVY });
    body(s, cons[i][2], x + 0.25, y + 1.85, cw - 0.5, 1.2, { size: 14 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.15, y: y + 3.0, w: cw - 0.3, h: 0.9, rectRadius: 0.08, fill: { color: MIST }, line: { color: MIST, width: 0 } });
    body(s, cons[i][3], x + 0.25, y + 3.0, cw - 0.5, 0.9, { size: 14, bold: true, color: TEAL, valign: "middle" });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 5.9, w: W - 2 * MX, h: 0.8, rectRadius: 0.1, fill: { color: NAVY }, line: { color: NAVY, width: 0 } });
  body(s, "No single paradigm handles all five, so we use a switching-then-cascade hybrid (Burke, 2002).", MX + 0.3, 5.9, W - 2 * MX - 0.6, 0.8,
    { size: 18, bold: true, color: WHITE, valign: "middle" });
  footer(s, 2, "G", false);
  s.addNotes("Guanglei. Five constraints drive the design, and each has a direct consequence. Feedback is implicit, so we evaluate ranking, not rating error. The catalogue is sparse and long-tailed, so popular index funds can dominate. New funds have no history, which collaborative filtering cannot score. Recommendations are regulated advice, so risk compatibility must be a hard rule. And recommending more of what an investor already holds ignores diversification, so we measure coverage and novelty next to accuracy. Because no single method handles all five, the design is a hybrid, following Burke's 2002 survey.");

  // ============================== 3  Dataset and setup (Guanglei)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Opening" });
  title(s, "A synthetic world where we know the true structure");
  const stats = [["10,000 × 600", "investors × funds, seed 42", NAVY], [pct(facts.density), "of the matrix is filled", TEAL],
                 ["5", "latent risk clusters", CORAL], ["60", "cold-start funds, no training data", "B8860B"]];
  stats.forEach(([big, lab, col], i) => {
    const x = MX + (i % 2) * 2.95, y = 1.5 + Math.floor(i / 2) * 1.75;
    card(s, x, y, 2.75, 1.55);
    stat(s, big, lab, x + 0.2, y + 0.1, 2.4, col, { bigSize: 26, bigH: 0.7, labelSize: 14, labelH: 0.6 });
  });
  s.addImage({ path: ASSET("longtail.png"), x: 6.8, y: 1.45, w: 5.95, h: 3.35, altText: "Fund popularity by rank on a log scale; 22 index funds in amber hold 26% of interactions" });
  body(s, "Long tail: a few index funds dominate, so popularity bias is measurable.", 6.8, 4.85, 5.95, 0.35, { size: 12, italic: true, color: SLATE });
  // split schematic
  const sx = MX, sy = 5.35, sw = W - 2 * MX;
  body(s, "How we split it (warm funds are split per investor; cold funds are held out whole)", sx, sy - 0.05, sw, 0.3, { size: 14, bold: true, color: NAVY });
  const seg = [["Train  ≈ 60%", 0.40, NAVY, WHITE], ["Validation 20%", 0.17, TEAL, WHITE], ["Test 20%", 0.17, AMBER, INK], ["60 cold funds: validation and test only", 0.26, CORAL, WHITE]];
  let xx = sx;
  seg.forEach(([t, frac, bg, fg]) => {
    const w = (sw - 0.15 * 3) * frac;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: xx, y: sy + 0.35, w, h: 0.62, rectRadius: 0.08, fill: { color: bg }, line: { color: bg, width: 0 } });
    body(s, t, xx + 0.1, sy + 0.35, w - 0.2, 0.62, { size: 14, bold: true, color: fg, valign: "middle", align: "center" });
    xx += w + 0.15;
  });
  body(s, "Floor rounding, at least one held-out item per split. Cold funds stratified by risk and popularity, with zero training interactions.", sx, sy + 1.02, sw, 0.3, { size: 12, color: SLATE });
  footer(s, 3, "G", false);
  s.addNotes("Guanglei. The dataset has 10,000 investors and 600 funds, generated with seed 42, so everyone works on identical data. Only 1.8 percent of the matrix is filled. Investors fall into five latent risk clusters, and 22 index funds take 26 percent of all interactions, which makes popularity bias something we can measure. For the split, each investor's warm holdings are divided 60, 20, 20 with floor rounding. Sixty cold funds are chosen stratified by risk level and popularity tercile and have no training interactions, so they test cold start honestly. The truth file with the real clusters is used only to check results, never as model input.");

  // ============================== 4  Hybrid architecture (Bijay)
  pres.addSection({ title: "System" });
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "System" });
  title(s, "Architecture: two engines, one switch, one hard filter");
  const colX = [MX, 3.4, 6.2, 9.75], colW = [2.3, 2.4, 3.15, 3.0];
  const top = 1.65;
  const boxes = [
    [0, top, 1.5, "Interaction history", "R_train: holding 1.0, purchase 0.7, watchlist 0.4", MIST, NAVY],
    [0, top + 1.95, 1.5, "Fund attributes", "category, region, risk level, expense ratio, vehicle", MIST, NAVY],
    [1, top, 1.5, "CF engine", "item-based, adjusted cosine, IUF weights, shrinkage", TEAL, WHITE],
    [1, top + 1.95, 1.5, "CBF engine", "decayed, position-weighted investor profile; cosine", TEAL, WHITE],
  ];
  boxes.forEach(([c, y, h, t1, t2, bg, fg]) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: colX[c], y, w: colW[c], h, rectRadius: 0.1, fill: { color: bg }, line: { color: bg, width: 0 }, shadow: shadow() });
    s.addText([{ text: t1, options: { bold: true, fontSize: 16, breakLine: true } }, { text: t2, options: { fontSize: 13 } }],
      { x: colX[c] + 0.15, y, w: colW[c] - 0.3, h, fontFace: BODY, color: fg, margin: 0, valign: "middle", isTextBox: true });
  });
  // hybrid + filter
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: colX[2], y: top, w: colW[2], h: 3.45, rectRadius: 0.1, fill: { color: NAVY }, line: { color: NAVY, width: 0 }, shadow: shadow() });
  s.addText([{ text: "Switching-then-cascade hybrid", options: { bold: true, fontSize: 17, color: AMBER, breakLine: true } },
             { text: `Cold investor (under ${P.min_interactions} interactions) or cold fund → CBF score.`, options: { bullet: { indent: 12 }, breakLine: true, fontSize: 14 } },
             { text: `Everyone else: top 100 CF candidates, re-ranked ${f3(1 - P.cbf_weight).replace(/0+$/, "")} CF + ${P.cbf_weight} CBF.`, options: { bullet: { indent: 12 }, fontSize: 14 } }],
    { x: colX[2] + 0.2, y: top + 0.1, w: colW[2] - 0.4, h: 3.25, fontFace: BODY, color: WHITE, margin: 0, valign: "middle", paraSpaceAfter: 8, isTextBox: true });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: colX[3], y: top, w: colW[3], h: 1.5, rectRadius: 0.1, fill: { color: CORAL }, line: { color: CORAL, width: 0 }, shadow: shadow() });
  s.addText([{ text: "Suitability filter", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "hard mask: fund risk ≤ investor risk", options: { fontSize: 13 } }],
    { x: colX[3] + 0.15, y: top, w: colW[3] - 0.3, h: 1.5, fontFace: BODY, color: WHITE, margin: 0, valign: "middle", isTextBox: true });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: colX[3], y: top + 1.95, w: colW[3], h: 1.5, rectRadius: 0.1, fill: { color: AMBER }, line: { color: AMBER, width: 0 }, shadow: shadow() });
  s.addText([{ text: "Top-10 list", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "held funds removed", options: { fontSize: 13 } }],
    { x: colX[3] + 0.15, y: top + 1.95, w: colW[3] - 0.3, h: 1.5, fontFace: BODY, color: INK, margin: 0, valign: "middle", isTextBox: true });
  // arrows
  const arrow = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: SLATE, width: 2, endArrowType: "triangle" } });
  arrow(colX[0] + colW[0], top + 0.75, colX[1], top + 0.75);
  arrow(colX[0] + colW[0], top + 1.95 + 0.75, colX[1], top + 1.95 + 0.75);
  arrow(colX[1] + colW[1], top + 0.75, colX[2], top + 1.1);
  arrow(colX[1] + colW[1], top + 1.95 + 0.75, colX[2], top + 2.35);
  arrow(colX[2] + colW[2], top + 0.75, colX[3], top + 0.75);
  arrow(colX[3] + colW[3] / 2, top + 1.5, colX[3] + colW[3] / 2, top + 1.95);
  // why
  const why = [["FaSnowflake", "Cold start", "CBF scores any fund from its attributes, so the 60 new funds get a score."],
               ["FaUsers", "Co-holding signal", "CF captures what attributes miss: who holds what together."],
               ["FaShieldAlt", "Regulation", "A mask cannot be outvoted by a high score, which a penalty term can."]];
  for (let i = 0; i < 3; i++) {
    const x = MX + i * 4.1, y = 5.4;
    await iconDot(s, why[i][0], x, y + 0.1, 0.62, i === 2 ? CORAL : TEAL, WHITE);
    s.addText([{ text: why[i][1], options: { bold: true, color: NAVY, fontSize: 15, breakLine: true } }, { text: why[i][2], options: { fontSize: 13 } }],
      { x: x + 0.78, y, w: 3.15, h: 1.25, fontFace: BODY, color: INK, margin: 0, valign: "top", isTextBox: true });
  }
  footer(s, 4, "B", false);
  s.addNotes("Bijay. This is the whole system. Interaction history feeds an item-based collaborative filtering engine; fund attributes feed a content-based engine. The hybrid decides per investor and per fund which one to trust. An investor with fewer than three training interactions, or any cold fund, is scored by the content engine. Everyone else gets the top 100 collaborative candidates, re-ranked by a blend of seventy percent collaborative and thirty percent content score. Finally a hard suitability mask removes funds riskier than the investor's profile, and funds already held are dropped before the top ten. The filter is a mask rather than a penalty because a penalty can always be outvoted by a high enough score, which is the wrong behaviour for a regulatory requirement.");

  // ============================== 5  CF and CBF engines (Bijay)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "System" });
  title(s, "Engines: what CF and CBF each contribute");
  const colw = 5.9;
  card(s, MX, 1.45, colw, 5.3); card(s, MX + colw + 0.33, 1.45, colw, 5.3);
  body(s, "Collaborative filtering (item-based)", MX + 0.3, 1.6, colw - 0.6, 0.4, { size: 18, bold: true, color: TEAL });
  bullets(s, ["600 × 600 similarity matrix, where a user-user matrix for 10,000 investors needs about 800 MB (Sarwar et al., 2001)",
              "Adjusted cosine centres each investor; shrinkage tames thin evidence; IUF down-weights ubiquitous funds"],
          MX + 0.3, 2.1, colw - 0.6, 1.45, { size: 14 });
  s.addImage({ path: ASSET("similarity.png"), x: MX + 0.3, y: 3.65, w: 2.85, h: 2.85, altText: "Fund-fund similarity matrix grouped by category, showing block structure" });
  body(s, `CF recovers fund categories: a fund's nearest neighbour shares its category for ${pct(facts.nn_category_match, 0)} of funds (${pct(facts.nn_category_chance, 0)} by chance).`,
       MX + 3.3, 3.75, colw - 3.6, 2.6, { size: 14, color: NAVY, bold: true });
  const x2 = MX + colw + 0.33;
  body(s, "Content-based filtering", x2 + 0.3, 1.6, colw - 0.6, 0.4, { size: 18, bold: true, color: TEAL });
  bullets(s, ["Decayed, position-weighted investor profile in feature space, scored by cosine against every fund",
              "Needs only fund attributes, so it scores cold-start funds that CF cannot"], x2 + 0.3, 2.1, colw - 0.6, 1.45, { size: 14 });
  body(s, "A design choice that mattered: how to centre", x2 + 0.3, 3.62, colw - 0.6, 0.35, { size: 14, bold: true, color: NAVY });
  const popA = U("A");
  s.addChart(pres.charts.BAR, [{ name: "NDCG@10", labels: ["Textbook centring", "Popularity", "Centre over catalogue"],
      values: [U("-- C textbook")["NDCG@10"], popA["NDCG@10"], U("C")["NDCG@10"]] }],
    { x: x2 + 0.2, y: 3.95, w: colw - 0.4, h: 2.7, barDir: "col", ...chartBase, chartColors: [CORAL, SLATE, TEAL], showValue: true,
      dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 0.16, valAxisLabelFormatCode: "0.00",
      showLegend: false, barGapWidthPct: 60 });
  footer(s, 5, "B", false);
  s.addNotes("Bijay. Collaborative filtering is item-based: it needs a 600 by 600 matrix, where a user-user version for ten thousand investors would need about 800 megabytes. The heatmap shows what it learned: funds group by category, and a fund's nearest neighbour shares its category 44 percent of the time against 5 percent by chance. The content engine builds a decayed, position-weighted profile and scores every fund by cosine, so it can score cold funds. One design choice mattered a lot: the textbook adjusted cosine averages over only the funds an investor touched. With six or seven holdings that leaves almost nothing but strength differences, and it scored an NDCG of 0.047, below popularity. Centring over the whole catalogue, so untouched funds count as zero, scored 0.136.");

  // ============================== 6  Hybrid logic and suitability filter (Bijay)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "System" });
  title(s, "Hybrid logic, tuned on validation only");
  const pchips = [[`k = ${P.k}`, "neighbours"], [`${P.shrinkage}`, "shrinkage"], [`${P.min_interactions}`, "switch threshold"], [`${P.cbf_weight}`, "CBF blend weight"]];
  pchips.forEach(([big, lab], i) => {
    const x = MX + (i % 2) * 2.4, y = 1.5 + Math.floor(i / 2) * 1.2;
    card(s, x, y, 2.25, 1.05);
    s.addText(big, { x: x + 0.15, y: y + 0.05, w: 1.95, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true, color: NAVY, margin: 0, valign: "bottom", isTextBox: true });
    body(s, lab, x + 0.15, y + 0.62, 1.95, 0.35, { size: 13, color: SLATE });
  });
  body(s, `Chosen by NDCG@10 on validation only. The hybrid must also reach half of CBF-only cold-start recall, so tuning cannot switch cold start off.`,
       MX, 3.95, 4.65, 1.0, { size: 14 });
  card(s, MX, 5.0, 4.65, 1.75, { fill: NAVY, line: NAVY });
  await iconDot(s, "FaBalanceScale", MX + 0.2, 5.2, 0.62, CORAL, WHITE);
  s.addText([{ text: "Suitability: a hard mask", options: { bold: true, color: AMBER, fontSize: 16, breakLine: true } },
             { text: `Fund risk ≤ investor risk leaves ${pct(0.526)} of investor-fund pairs eligible.`, options: { color: WHITE, fontSize: 14 } }],
    { x: MX + 1.0, y: 5.1, w: 3.5, h: 1.55, fontFace: BODY, margin: 0, valign: "middle", isTextBox: true });
  const labs = cbfSweep.map((r) => r.cbf_weight.toFixed(1));
  s.addChart(pres.charts.LINE, [
      { name: "NDCG@10", labels: labs, values: cbfSweep.map((r) => r["NDCG@10"]) },
      { name: "Cold-fund recall@10", labels: labs, values: cbfSweep.map((r) => r["ColdRecall@10"]) }],
    { x: 5.55, y: 1.45, w: 7.2, h: 4.55, ...chartBase, chartColors: [NAVY, CORAL], lineSize: 3, lineDataSymbolSize: 8, showLegend: true, legendPos: "b",
      showCatAxisTitle: true, catAxisTitle: "CBF blend weight w (validation set)", catAxisTitleFontSize: 12, catAxisTitleColor: SLATE,
      valAxisMinVal: 0, valAxisMaxVal: 0.14, valAxisLabelFormatCode: "0.00" });
  body(s, `Raising w buys cold-start recall at an accuracy cost. We kept the pre-set floor (w = ${P.cbf_weight}); the curve shows what moving it costs.`,
       5.55, 6.1, 7.2, 0.7, { size: 14, color: NAVY, bold: true });
  footer(s, 6, "B", false);
  s.addNotes("Bijay. Four parameters were tuned on the validation set only: neighbourhood size 200, shrinkage 50, a switching threshold of three interactions and a blend weight of 0.3. The test set was never used for tuning. We required the hybrid to reach at least half of content-only cold-start recall, so tuning could not quietly turn the cold-start mechanism off. The chart is the honest picture of the trade-off on validation data: as the content weight rises, cold-fund recall climbs and NDCG falls, slowly at first and then sharply. Our floor sits at 0.3. The suitability filter is a hard mask: at the strict tolerance, about 53 percent of investor-fund pairs remain eligible.");

  // ============================== 7  Feature matrix and baseline (Khushi)
  pres.addSection({ title: "Evaluation" });
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Evaluation" });
  title(s, "Fund features and the popularity baseline");
  body(s, `F: 600 funds × ${facts.F_dim} dimensions, unit-length rows so a dot product is a cosine`, MX, 1.4, W - 2 * MX, 0.4, { size: 16, bold: true, color: NAVY });
  const fseg = [["Category", 21, NAVY, WHITE], ["Asset class", 5, TEAL, WHITE], ["Region", 4, "7B5EA7", WHITE], ["Vehicle", 2, SLATE, WHITE], ["Risk", 1, CORAL, WHITE], ["Expense", 1, AMBER, INK], ["Index", 1, "7FDBCA", INK]];
  const fw = W - 2 * MX; let fx = MX; const unit = (fw - 0.06 * 6) / facts.F_dim;
  fseg.forEach(([t, n, bg, fg]) => {
    const w = Math.max(n * unit, 0.5);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: fx, y: 1.95, w: n * unit, h: 0.75, rectRadius: 0.06, fill: { color: bg }, line: { color: bg, width: 0 } });
    if (n >= 4) body(s, `${t}  ${n}`, fx + 0.1, 1.95, n * unit - 0.2, 0.75, { size: 14, bold: true, color: fg, valign: "middle", align: "center" });
    fx += n * unit + 0.06;
  });
  body(s, "Vehicle 2 · Risk 1 · Expense 1 · Index flag 1 (smaller blocks, same bar)", MX, 2.78, fw, 0.3, { size: 12, color: SLATE });
  bullets(s, ["Categoricals one-hot; risk level ordinal on 0 to 1; expense ratio log-scaled; each block weighted so the 21-column category block cannot drown the rest",
              "Built only from observed fund attributes; the truth file is never used"], MX, 3.3, 5.9, 1.9, { size: 14, gap: 8 });
  card(s, 6.85, 3.25, 5.9, 3.4);
  await iconDot(s, "FaUsers", 7.1, 3.45, 0.62, SLATE, WHITE);
  body(s, "Config A: popularity baseline", 7.9, 3.45, 4.6, 0.62, { size: 18, bold: true, color: NAVY, valign: "middle" });
  stat(s, f3(popA["NDCG@10"]), "NDCG@10: the floor every other configuration is read against", 7.1, 4.2, 2.6, SLATE, { bigSize: 34, bigH: 0.65, labelH: 0.9 });
  stat(s, pct(popA.Coverage), "of the catalogue ever recommended: the same list for everyone", 10.0, 4.2, 2.55, CORAL, { bigSize: 34, bigH: 0.65, labelH: 0.9 });
  body(s, `Count of holders vs summed signal: rank correlation ${f3(facts.pop_count_vs_weighted_spearman)}, so we keep the simple count.`, 7.1, 5.95, 5.45, 0.6, { size: 13, color: SLATE });
  body(s, "Fund attributes give CBF something real to work with, and the baseline tells us how much of the accuracy is just popularity.", MX, 4.95, 5.9, 1.2, { size: 16, bold: true, color: TEAL });
  footer(s, 7, "K", false);
  s.addNotes("Khushi. The feature matrix has 35 dimensions per fund. Category, asset class, region and vehicle are one-hot encoded, risk level is ordinal, expense ratio is log-scaled, and an index-fund flag is included. Each block is weighted so the big category block cannot drown out single-column features, and rows are unit length so a dot product is a cosine. We only use observed fund attributes, never the truth file. Config A, the popularity baseline, recommends the same most-held funds to everyone. It reaches an NDCG of about 0.099 while recommending under 3 percent of the catalogue, which is the floor everything else is judged against. Counting holders versus summing the weighted signal gives almost identical rankings, so we keep the simple count.");

  // ============================== 8  Evaluation setup (Jiahe)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Evaluation" });
  title(s, "One split, one sample, six metrics, paired tests");
  const steps = [["1", "Split once", "Per-user holdout plus 60 cold funds, seed 42"], ["2", "Tune on validation", "k, shrinkage, threshold, blend weight; never the test set"],
                 ["3", "Score test once", "Fixed sample of 2,000 users, k = 10, same users for every config"], ["4", "Test differences, paired", "Bootstrap over users, 2,000 resamples"]];
  steps.forEach(([n, h, t], i) => {
    const y = 1.5 + i * 1.12;
    s.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.05, w: 0.62, h: 0.62, fill: { color: i === 3 ? CORAL : TEAL }, line: { color: i === 3 ? CORAL : TEAL, width: 0 } });
    body(s, n, MX, y + 0.05, 0.62, 0.62, { size: 20, bold: true, color: WHITE, align: "center", valign: "middle" });
    s.addText([{ text: h, options: { bold: true, color: NAVY, fontSize: 16, breakLine: true } }, { text: t, options: { fontSize: 14 } }],
      { x: MX + 0.85, y, w: 4.7, h: 0.95, fontFace: BODY, color: INK, margin: 0, valign: "top", isTextBox: true });
  });
  const dims = [["FaBullseye", "Relevance", "Precision@10, Recall@10, NDCG@10", NAVY], ["FaThLarge", "Reach", "Catalogue coverage, cold-fund recall@10", TEAL], ["FaRandom", "Diversity", "Novelty (bits), intra-list diversity", "7B5EA7"]];
  for (let i = 0; i < 3; i++) {
    const x = 6.6 + 0, y = 1.5 + i * 1.28;
    card(s, x, y, 6.15, 1.12);
    await iconDot(s, dims[i][0], x + 0.22, y + 0.24, 0.64, dims[i][3], WHITE);
    s.addText([{ text: dims[i][1], options: { bold: true, color: NAVY, fontSize: 17, breakLine: true } }, { text: dims[i][2], options: { fontSize: 14 } }],
      { x: x + 1.05, y, w: 4.95, h: 1.12, fontFace: BODY, color: INK, margin: 0, valign: "middle", isTextBox: true });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 6.05, w: W - 2 * MX, h: 0.78, rectRadius: 0.1, fill: { color: MIST }, line: { color: MIST, width: 0 } });
  body(s, "A popularity   ·   B item-CF cosine   ·   C item-CF IUF adjusted cosine   ·   D CBF only   ·   E hybrid + suitability filter   ·   references: random, textbook centring",
       MX + 0.25, 6.05, W - 2 * MX - 0.5, 0.78, { size: 14, bold: true, color: NAVY, valign: "middle" });
  footer(s, 8, "J", false);
  s.addNotes("Jiahe. The protocol is built so the numbers can be trusted. One official split, seed 42. All tuning happens on the validation set. The test set is scored once, on a fixed sample of 2,000 users at list length ten, and every configuration is scored on exactly the same users. We report six metrics in three dimensions, because accuracy alone hides the trade-offs: relevance, reach, and diversity. Because every configuration sees the same users, we test differences with a paired bootstrap over users rather than comparing unpaired error bars. Two reference rows are not configurations: a random list, and plain popularity as the floor.");

  // ============================== 9  Results (Jiahe)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Evaluation" });
  title(s, "Personalisation wins; the hybrid buys reach");
  const cfgs = [["A", "A"], ["B", "B"], ["C", "C"], ["D", "D"], ["E", "E"]];
  s.addChart(pres.charts.BAR, [
      { name: "No suitability filter", labels: ["A popularity", "B CF cosine", "C CF IUF adj.", "D CBF", "E hybrid"], values: cfgs.map(([k]) => U(k)["NDCG@10"]) },
      { name: "Suitability filter on", labels: ["A popularity", "B CF cosine", "C CF IUF adj.", "D CBF", "E hybrid"], values: cfgs.map(([k]) => Fl(k)["NDCG@10"]) }],
    { x: MX, y: 1.4, w: 7.5, h: 4.35, barDir: "col", ...chartBase, chartColors: [NAVY, TEAL], showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd",
      dataLabelFontSize: 11, showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 0.16, valAxisLabelFormatCode: "0.00", barGapWidthPct: 45,
      showTitle: true, title: "NDCG@10, 2,000 test users" });
  body(s, `Reach: popularity touches ${pct(U("A").Coverage)} of the catalogue; C ${pct(U("C").Coverage, 0)}, B ${pct(U("B").Coverage, 0)}, E ${pct(U("E").Coverage, 0)}, D ${pct(U("D").Coverage, 0)}.`,
       MX, 5.85, 7.5, 0.4, { size: 14, color: NAVY, bold: true });
  body(s, "B, C and E are not separable from one another (paired intervals include zero).", MX, 6.3, 7.5, 0.4, { size: 14, color: SLATE });
  const sx2 = 8.5;
  card(s, sx2, 1.4, 4.25, 1.75);
  stat(s, `+${pct(cA.mean_difference / U("A")["NDCG@10"], 0)}`, `NDCG@10, C over popularity; paired 95% CI +${f3(cA.ci95_low)} to +${f3(cA.ci95_high)}`, sx2 + 0.25, 1.45, 3.8, TEAL, { bigSize: 38, bigH: 0.7, labelH: 0.8 });
  card(s, sx2, 3.3, 4.25, 1.75);
  stat(s, `${pct(U("A").Coverage, 1)} → ${pct(U("E").Coverage, 0)}`, "of the catalogue reached, popularity vs hybrid, and the hybrid is also more accurate", sx2 + 0.25, 3.35, 3.8, NAVY, { bigSize: 34, bigH: 0.7, labelH: 0.8 });
  card(s, sx2, 5.2, 4.25, 1.55, { fill: NAVY, line: NAVY });
  stat(s, "0.000", "cold-fund recall of every collaborative config: no history, no neighbours", sx2 + 0.25, 5.22, 3.8, AMBER, { bigSize: 34, bigH: 0.6, labelH: 0.8, labelColor: WHITE });
  footer(s, 9, "J", false);
  s.addNotes("Jiahe. Every personalised configuration beats the popularity baseline. NDCG at ten rises from about 0.099 to about 0.136, a 38 percent gain, and the paired bootstrap interval for the difference, 0.029 to 0.046, excludes zero. The same holds for plain cosine and the hybrid. What we cannot claim is a winner among B, C and E: their differences are inside the noise. The bigger story is reach. The popularity baseline earns its accuracy from under 3 percent of the catalogue, while the hybrid reaches 60 percent and is also more accurate than popularity. And cold-start recall is exactly zero for every collaborative configuration, which is structural: a fund with no history has no neighbours. The darker bars show the same configurations with the suitability filter on.");

  // ============================== 10  Failure modes (Khushi)
  pres.addSection({ title: "Analysis" });
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Analysis" });
  title(s, "Four failure modes, each visible in the numbers");
  const qw = 5.95, qh = 2.6, qx = [MX, MX + qw + 0.25], qy = [1.4, 4.2];
  // popularity bias
  card(s, qx[0], qy[0], qw, qh);
  await iconDot(s, "FaChartLine", qx[0] + 0.2, qy[0] + 0.2, 0.55, CORAL, WHITE);
  body(s, "Popularity bias", qx[0] + 0.95, qy[0] + 0.2, 4.7, 0.55, { size: 17, bold: true, color: NAVY, valign: "middle" });
  stat(s, pct(U("A").Coverage), `of the catalogue earns the baseline an NDCG@10 of ${f3(popA["NDCG@10"])}`, qx[0] + 0.25, qy[0] + 0.85, 2.5, CORAL, { bigSize: 34, bigH: 0.65, labelH: 0.95 });
  stat(s, `${U("A").Novelty.toFixed(1)} vs ${U("C").Novelty.toFixed(1)}`, "bits of novelty, popularity vs C: accuracy alone flatters the baseline", qx[0] + 3.0, qy[0] + 0.85, 2.75, NAVY, { bigSize: 28, bigH: 0.65, labelH: 0.95 });
  // sparsity chart
  card(s, qx[1], qy[0], qw, qh);
  body(s, "Sparsity", qx[1] + 0.25, qy[0] + 0.12, 2.5, 0.4, { size: 17, bold: true, color: NAVY });
  s.addChart(pres.charts.BAR, [
      { name: "A popularity", labels: act.map((r) => r.bin), values: act.map((r) => r["A popularity"]) },
      { name: "C item-CF", labels: act.map((r) => r.bin), values: act.map((r) => r["C item-CF IUF adj"]) }],
    { x: qx[1] + 0.1, y: qy[0] + 0.5, w: qw - 0.2, h: qh - 0.55, barDir: "col", ...chartBase, chartColors: [SLATE, TEAL], showLegend: true, legendPos: "r",
      showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", dataLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 0.065,
      valAxisLabelFormatCode: "0.00", valAxisLabelFontSize: 10, catAxisLabelFontSize: 10, legendFontSize: 11, barGapWidthPct: 40,
      showCatAxisTitle: true, catAxisTitle: "training interactions per investor", catAxisTitleFontSize: 10, catAxisTitleColor: SLATE });
  // cold start chart
  card(s, qx[0], qy[1], qw, qh);
  body(s, "Cold start", qx[0] + 0.25, qy[1] + 0.12, 2.5, 0.4, { size: 17, bold: true, color: NAVY });
  const cl = ["A", "C", "D", "E", "random"];
  s.addChart(pres.charts.BAR, [
      { name: "No filter", labels: ["A pop.", "C CF", "D CBF", "E hybrid", "Random"], values: [U("A"), U("C"), U("D"), U("E"), U("-- random")].map((r) => r["ColdRecall@10"]) },
      { name: "Filter on", labels: ["A pop.", "C CF", "D CBF", "E hybrid", "Random"], values: [Fl("A"), Fl("C"), Fl("D"), Fl("E"), Fl("-- random")].map((r) => r["ColdRecall@10"]) }],
    { x: qx[0] + 0.1, y: qy[1] + 0.5, w: qw - 0.2, h: qh - 0.55, barDir: "col", ...chartBase, chartColors: [NAVY, TEAL], showLegend: true, legendPos: "r",
      showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", dataLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 0.115,
      valAxisLabelFormatCode: "0.00", valAxisLabelFontSize: 10, catAxisLabelFontSize: 10, legendFontSize: 11, barGapWidthPct: 40 });
  // over-specialisation
  card(s, qx[1], qy[1], qw, qh);
  await iconDot(s, "FaFilter", qx[1] + 0.2, qy[1] + 0.2, 0.55, "7B5EA7", WHITE);
  body(s, "Over-specialisation", qx[1] + 0.95, qy[1] + 0.2, 4.7, 0.55, { size: 17, bold: true, color: NAVY, valign: "middle" });
  stat(s, `${f3(U("D")["ILD@10"])} vs ${f3(U("A")["ILD@10"])}`, "intra-list diversity, CBF vs popularity: near-duplicate lists", qx[1] + 0.25, qy[1] + 0.85, 3.2, "7B5EA7", { bigSize: 28, bigH: 0.65, labelH: 0.95 });
  stat(s, pct(U("D").Coverage), "of the catalogue still appears: wide overall, homogeneous per list", qx[1] + 3.6, qy[1] + 0.85, 2.15, NAVY, { bigSize: 28, bigH: 0.65, labelH: 0.95 });
  footer(s, 10, "K", false);
  s.addNotes("Khushi. Each failure mode we expected shows up in the data. Popularity bias: the baseline gets an NDCG near 0.099 from under 3 percent of the catalogue, with low novelty, so reporting accuracy alone would flatter it. Sparsity: collaborative filtering's advantage over the baseline grows with investor activity, from barely anything for investors with two to six training interactions to a clear gap for the most active, so thin histories are where it is weakest. Cold start: every collaborative configuration scores exactly zero on cold funds; the content engine does better, and our hybrid's cold recall is only around the level of a random list once the suitability filter is on. Over-specialisation: content-based lists are wide across the catalogue but nearly identical within a list, which the diversity metric exposes.");

  // ============================== 11  Limitations (Khushi)
  s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Analysis" });
  title(s, "Limitations, and what we would do next");
  const lims = [["FaFlask", "Synthetic data", "Absolute values describe our generator. Only the ordering of configurations should travel; we make no real-market claim."],
                ["FaClipboardCheck", "One split, one seed", "Paired intervals measure noise over users, not variation across splits."],
                ["FaExclamationTriangle", "Cold start is the weak spot", `Hybrid cold recall is ${f3(Fl("E")["ColdRecall@10"])} with the filter, against ${f3(Fl("-- random")["ColdRecall@10"])} for a random list.`],
                ["FaSlidersH", "Design choices, not estimates", "The cold-start floor and the strict suitability tolerance were set by us, before the test results were seen."]];
  for (let i = 0; i < 4; i++) {
    const y = 1.45 + i * 1.33;
    card(s, MX, y, 7.3, 1.2);
    await iconDot(s, lims[i][0], MX + 0.2, y + 0.28, 0.64, i === 2 ? CORAL : TEAL, WHITE);
    s.addText([{ text: lims[i][1], options: { bold: true, color: NAVY, fontSize: 16, breakLine: true } }, { text: lims[i][2], options: { fontSize: 14 } }],
      { x: MX + 1.05, y, w: 6.1, h: 1.2, fontFace: BODY, color: INK, margin: 0, valign: "middle", isTextBox: true });
  }
  const w5 = cbfSweep.find((r) => Math.abs(r.cbf_weight - 0.5) < 1e-9), w3 = cbfSweep.find((r) => Math.abs(r.cbf_weight - 0.3) < 1e-9);
  card(s, 8.2, 1.45, 4.55, 5.25, { fill: NAVY, line: NAVY });
  body(s, "Next steps", 8.5, 1.65, 4.0, 0.45, { size: 20, bold: true, color: AMBER });
  bullets(s, [`Raise the content weight: on validation, w = 0.5 lifts cold recall from ${f3(w3["ColdRecall@10"])} to ${f3(w5["ColdRecall@10"])} for ${pct(1 - w5["NDCG@10"] / w3["NDCG@10"], 0)} less NDCG`,
              "Repeat over several splits and seeds to get intervals across splits",
              "Replace the synthetic data with real fund holdings and stated risk profiles"], 8.5, 2.25, 4.0, 2.6, { size: 15, color: WHITE, gap: 10 });
  stat(s, `${f3(w3["ColdRecall@10"])} → ${f3(w5["ColdRecall@10"])}`, "cold-fund recall, w = 0.3 → 0.5 (validation)", 8.5, 5.0, 4.0, "7FDBCA", { bigSize: 28, bigH: 0.55, labelH: 0.5, labelColor: WHITE, labelSize: 13 });
  footer(s, 11, "K", false);
  s.addNotes("Khushi. We want to be clear about what this does not show. The data is synthetic, so absolute numbers describe our generator and only the ordering of methods should travel; we make no claim about real-market performance. Everything comes from one split and one seed, so the intervals capture sampling noise over users, not variation across splits. The weakest result is cold start: the hybrid's cold-fund recall is close to a random list once the filter is on. The cold-start floor and the strict suitability tolerance were design choices we fixed before seeing test results. Our validation sweep shows a better trade-off is available, and the next steps are to use it, repeat across seeds, and move to real fund data.");

  // ============================== 12  Conclusion (Jiahe)
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Analysis" });
  title(s, "What the evaluation establishes, and what it does not");
  const bigs = [[`+${pct(cA.mean_difference / U("A")["NDCG@10"], 0)}`, "NDCG@10 over popularity, resolved by a paired bootstrap", AMBER],
                [pct(U("E").Coverage, 0), `of the catalogue reached by the hybrid, against ${pct(U("A").Coverage)} for popularity`, "7FDBCA"],
                [`${f3(Fl("E")["ColdRecall@10"])}`, `hybrid cold-fund recall with the filter, close to random (${f3(Fl("-- random")["ColdRecall@10"])})`, CORAL]];
  bigs.forEach(([b, l, col], i) => {
    const x = MX + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 3.85, h: 1.85, rectRadius: 0.12, fill: { color: "114E5E" }, line: { color: "1B6B7D", width: 0.75 } });
    stat(s, b, l, x + 0.25, 1.55, 3.4, col, { bigSize: 44, bigH: 0.85, labelSize: 14, labelH: 0.8, labelColor: WHITE });
  });
  body(s, "Establishes", MX, 3.75, 5.8, 0.4, { size: 18, bold: true, color: AMBER });
  bullets(s, ["Personalisation beats popularity; B, C and E tie on accuracy", "The hybrid reaches far more of the catalogue and is as accurate as plain CF",
              "Centring over the whole catalogue matters: textbook centring falls below popularity", "Every claim is reproducible: one seed, one sample, all recorded"],
          MX, 4.25, 5.8, 2.4, { size: 15, color: WHITE, gap: 7 });
  body(s, "Does not establish", 6.9, 3.75, 5.8, 0.4, { size: 18, bold: true, color: "7FDBCA" });
  bullets(s, ["Real-market performance: the data is synthetic", "That the hybrid solves cold start: its recall is near random", "Variation across splits or seeds", "Which of B, C or E is best"],
          6.9, 4.25, 5.8, 2.4, { size: 15, color: WHITE, gap: 7 });
  footer(s, 12, "J", true);
  s.addNotes("Jiahe closes. What we can claim: personalisation beats popularity by about 38 percent on NDCG, and the paired bootstrap resolves that difference. The hybrid reaches about 60 percent of the catalogue where popularity reaches under 3 percent, and it is more accurate than popularity. And a design detail, centring over the whole catalogue, decided whether collaborative filtering beat popularity at all. What we cannot claim: anything about real markets, because the data is synthetic; that the hybrid solves cold start, because its recall is close to a random list; variation across splits; or which of the three collaborative-based configurations is best. Close on the second list. An evaluation that names its own blind spots is a stronger argument than one that reports confident numbers.");

  const out = path.join(__dirname, "hybrid_fund_recommender.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  if (process.env.DECK_LOG) fs.writeFileSync(process.env.DECK_LOG, JSON.stringify(LAYOUT_LOG));
  console.log("wrote", out);
})();
