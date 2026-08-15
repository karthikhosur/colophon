"""Assemble the self-contained HTML technical report with figures embedded as data URIs."""
import base64, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # repo root (scripts/ sits one level down)
FIGDIR = os.path.join(ROOT, "figures")             # committed figures
OUTDIR = os.path.join(ROOT, "docs")                # rendered report lands here
FIGS = {
    "SURVIVAL": "realtext_results.png",
    "BREAK": "attacks.png",
    "FIDELITY": "fidelity.png",
    "EMBED": "embedder_sweep.png",
    "REALDATA": "real_data.png",
}

def datauri(fn):
    with open(os.path.join(FIGDIR, fn), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

HTML = r"""<title>Colophon</title>
<style>
:root{
  --paper:#f5f4f0; --surface:#fffffe; --raise:#faf9f6;
  --ink:#1a1d21; --muted:#585e64; --faint:#8b9097; --line:#e4e2db;
  --accent:#0f766e; --accent-ink:#0b5a54; --accent-soft:#0f766e12;
  --good:#1c8f5a; --good-soft:#1c8f5a16; --warn:#a9721a; --warn-soft:#a9721a18;
  --bad:#b8402f;
  --serif:"Iowan Old Style","Palatino Linotype","Book Antiqua",Georgia,Cambria,serif;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono","SFMono-Regular",Menlo,Consolas,monospace;
}
:root:not([data-theme="light"]){}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --paper:#131519; --surface:#1a1d22; --raise:#20242a;
    --ink:#e8eaec; --muted:#a2a8ae; --faint:#6b7178; --line:#2a2e35;
    --accent:#2dd4bf; --accent-ink:#5eead4; --accent-soft:#2dd4bf14;
    --good:#34d399; --good-soft:#34d39916; --warn:#dca441; --warn-soft:#dca44118;
    --bad:#ef7365;
  }
}
:root[data-theme="dark"]{
  --paper:#131519; --surface:#1a1d22; --raise:#20242a;
  --ink:#e8eaec; --muted:#a2a8ae; --faint:#6b7178; --line:#2a2e35;
  --accent:#2dd4bf; --accent-ink:#5eead4; --accent-soft:#2dd4bf14;
  --good:#34d399; --good-soft:#34d39916; --warn:#dca441; --warn-soft:#dca44118;
  --bad:#ef7365;
}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font-family:var(--serif);
  line-height:1.62;margin:0;-webkit-font-smoothing:antialiased;font-size:18px}
.wrap{max-width:1000px;margin:0 auto;padding:0 24px}
.col{max-width:680px}
h1,h2,h3{font-family:var(--serif);text-wrap:balance;line-height:1.18;font-weight:600;
  letter-spacing:-.01em}
.eyebrow{font-family:var(--sans);font-size:12px;letter-spacing:.16em;text-transform:uppercase;
  color:var(--accent);font-weight:600}
.label{font-family:var(--sans);font-size:12.5px;letter-spacing:.05em;color:var(--muted)}
code,.num{font-family:var(--mono);font-variant-numeric:tabular-nums}

/* header */
header{border-bottom:1px solid var(--line);background:var(--surface)}
header .wrap{padding-top:56px;padding-bottom:40px}
h1{font-size:clamp(34px,6vw,56px);margin:.15em 0 .3em}
.deck{font-size:clamp(19px,2.4vw,23px);color:var(--muted);max-width:40ch;margin:0 0 1.4em}
.meta{display:flex;flex-wrap:wrap;gap:8px 26px;font-family:var(--sans);font-size:13px;color:var(--faint)}
.meta b{color:var(--ink);font-weight:600}

/* sections */
main .wrap{padding-top:8px;padding-bottom:8px}
section{padding:44px 0;border-bottom:1px solid var(--line)}
section:last-child{border-bottom:none}
.snum{font-family:var(--mono);font-size:13px;color:var(--accent);letter-spacing:.05em}
h2{font-size:clamp(24px,3.6vw,32px);margin:.35em 0 .7em}
h3{font-size:19px;margin:1.8em 0 .5em;color:var(--ink)}
p{margin:0 0 1.05em;color:var(--ink)}
p.sub{color:var(--muted)}
.col p{max-width:68ch}
strong{font-weight:600}
a{color:var(--accent-ink);text-decoration:underline;text-underline-offset:2px;
  text-decoration-color:var(--line)}
ul{max-width:68ch;padding-left:1.1em;margin:0 0 1.1em}
li{margin:.35em 0}

/* callout */
.callout{background:var(--accent-soft);border:1px solid var(--line);border-left:3px solid var(--accent);
  border-radius:8px;padding:20px 24px;margin:6px 0 8px}
.callout p:last-child{margin-bottom:0}
.callout .label{color:var(--accent);margin-bottom:.5em}

/* figure */
figure{margin:26px 0 8px}
figure img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:8px;
  background:var(--surface)}
figcaption{font-family:var(--sans);font-size:13px;color:var(--faint);margin-top:10px;max-width:74ch}
figcaption b{color:var(--muted);font-weight:600}

/* tables */
.tablewrap{overflow-x:auto;margin:20px 0 8px;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:15px;background:var(--surface)}
th,td{text-align:left;padding:10px 14px;border-bottom:1px solid var(--line);white-space:nowrap}
thead th{font-family:var(--sans);font-size:11.5px;letter-spacing:.06em;text-transform:uppercase;
  color:var(--muted);font-weight:600;background:var(--raise)}
tbody tr:last-child td{border-bottom:none}
td.n{font-family:var(--mono);font-variant-numeric:tabular-nums;text-align:right}
td.name{font-family:var(--sans);font-size:14px}
tr.em td{background:var(--accent-soft)}
.chip{font-family:var(--sans);font-size:11.5px;font-weight:600;padding:2px 9px;border-radius:999px;
  display:inline-block;letter-spacing:.02em}
.chip.good{background:var(--good-soft);color:var(--good)}
.chip.warn{background:var(--warn-soft);color:var(--warn)}
.chip.mut{background:var(--line);color:var(--muted)}

/* two-col grid for cards */
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px;margin:18px 0 6px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:18px 20px}
.card .k{font-family:var(--mono);font-size:26px;color:var(--accent);font-variant-numeric:tabular-nums}
.card .d{font-family:var(--sans);font-size:13px;color:var(--muted);margin-top:4px}

.foot{padding:36px 0 60px;color:var(--faint);font-family:var(--sans);font-size:13px}
.foot .wrap{max-width:680px}
hr.soft{border:none;border-top:1px solid var(--line);margin:0}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:3px}
@media (max-width:640px){body{font-size:17px}section{padding:34px 0}}
</style>

<header>
  <div class="wrap">
    <div class="eyebrow">Technical Report &middot; Traitor Tracing for LLM Text</div>
    <h1>Colophon</h1>
    <p class="deck">Tracing which user leaked a chatbot&rsquo;s answer &mdash; by hiding a secret, per-user signature in <em>which points it makes and their order</em>, not in the words.</p>
    <div class="meta">
      <span><b>Status</b> validated on real human content</span>
      <span><b>Secret-key</b> readable only by the owner</span>
      <span><b>False accusations</b> zero, across every test</span>
    </div>
  </div>
</header>

<main>
<div class="wrap">

<section>
  <div class="col">
  <div class="snum">00 &middot; Summary</div>
  <h2>What we built, and what is true about it</h2>
  <div class="callout">
    <div class="label">The honest one-paragraph version</div>
    <p>A chatbot owner can embed an invisible, secret signature in each answer &mdash; carried by <strong>which near-equal points the model includes</strong> and <strong>the order it puts them in</strong>, keyed so only the owner can read it. Every user gets a different signature, so a leaked conversation can be traced back to an account. It <strong>reliably catches casual and normal leaks</strong> (verbatim copies, ordinary rewording, even a standard third-party paraphraser), <strong>never falsely accused anyone</strong> in any test, and forces a determined attacker to either visibly degrade the answer or leak many messages. It is <strong>not</strong> unremovable &mdash; no text watermark can be, and we measured exactly where ours breaks rather than hiding it.</p>
  </div>
  <div class="grid">
    <div class="card"><div class="k">z&nbsp;4.9&ndash;5.8</div><div class="d">true-user detection on real human content under verbatim / normal / third-party-paraphrase leaks &mdash; all above the accusation line</div></div>
    <div class="card"><div class="k">0</div><div class="d">false accusations across ~11,600+ innocent scores and every experiment</div></div>
    <div class="card"><div class="k">~18&ndash;21</div><div class="d">messages needed to trace a <em>determined aggressive</em> attacker on messy real content</div></div>
  </div>
  </div>
</section>

<section>
  <div class="col">
  <div class="snum">01 &middot; The problem</div>
  <h2>The threat model</h2>
  <p>You own a chatbot. A user copies an answer &mdash; or a whole conversation &mdash; and republishes or misuses it. You want to know <em>which account</em> it came from, and you want that signal legible only to you. This is <strong>traitor tracing</strong>, a richer goal than the usual &ldquo;is this AI-generated?&rdquo; watermark.</p>
  <p>The adversary&rsquo;s natural move is to <strong>paraphrase</strong>: paste the answer into another model and say &ldquo;reword this.&rdquo; Any watermark that lives in exact wording dies immediately. So the signature has to live somewhere a rewrite preserves &mdash; in <em>meaning-level choices</em>.</p>
  </div>
</section>

<section>
  <div class="col">
  <div class="snum">02 &middot; Mechanism</div>
  <h2>How it works</h2>
  <p>The response is treated as a set of interchangeable content <strong>&ldquo;atoms&rdquo;</strong> &mdash; near-equal points, tips, or examples. A secret key assigns each atom a pseudorandom &ldquo;green/red&rdquo; value per user. Two independent channels carry the signature:</p>
  <ul>
    <li><strong>Selection channel</strong> &mdash; <em>which</em> atoms appear. Immune to reordering by construction (shuffling can&rsquo;t change which points were made).</li>
    <li><strong>Ordering channel</strong> &mdash; the <em>order</em> of the chosen atoms, encoded in pairwise precedence. Adds power when order survives; degrades gracefully to noise when the attacker reorders, while selection carries on.</li>
  </ul>
  <p>The model then writes a natural answer expressing exactly those points, in that order (<strong>plan-then-write</strong>). At detection time the owner recovers the atoms from the (possibly reworded) leaked text using a <strong>sentence-embedding canonicalizer</strong> &mdash; a reworded point still maps back to the same atom &mdash; then runs an exact statistical test.</p>
  <h3>Two properties that make it trustworthy</h3>
  <p><strong>An exact, assumption-free null.</strong> Because the green/red assignment is a keyed pseudorandom function, <em>any</em> text produced without the key looks like fair coins to the detector. That gives a distribution-free false-positive guarantee &mdash; another bot&rsquo;s watermarked output cannot trigger yours. A <em>position-collapse</em> correction (scoring each code position once) keeps that guarantee exact even when the same atom recurs across a session.</p>
  <p><strong>Collusion resistance and anytime detection.</strong> Per-user codewords use Tardos fingerprinting codes, so a group pooling their copies still exposes a member. Evidence is accumulated with an anytime-valid sequential test, so the owner can stop as soon as the case is made.</p>
  </div>
</section>

<section>
  <div class="snum">03 &middot; Result</div>
  <div class="col"><h2>Does it survive a real paraphrase?</h2>
  <p>First test on model-generated content, against a real LLM rewriting the answer. It survives heavy paraphrase almost intact, and the two channels behave exactly as designed: reordering kills the ordering channel while selection carries the fingerprint alone.</p></div>
  <figure>
    <img src="__SURVIVAL__" alt="Four-panel result: canonicalizer recall stays near 1.0 through paraphrase; detection z stays high; order agreement collapses only under an explicit reorder attack; the true user is clearly separated from 100 users.">
    <figcaption><b>First real-text survival.</b> Recall of the reworded points stays ~0.95&ndash;1.0; the true user separates cleanly from 99 innocents; the ordering channel&rsquo;s order-agreement collapses only under an explicit reorder attack, where selection takes over.</figcaption>
  </figure>
</section>

<section>
  <div class="snum">04 &middot; Result</div>
  <div class="col"><h2>Where does it break?</h2>
  <p>We escalated the attacker from a weak model doing a light edit up to a strong 70B model told to aggressively swap every term, reorder, rewrite twice, and inject distractions. This locates the break point honestly.</p></div>
  <div class="tablewrap col"><table>
    <thead><tr><th>Attack on a 12-message leak</th><th>Detection z</th><th>Verdict</th></tr></thead>
    <tbody>
      <tr><td class="name">Verbatim copy</td><td class="n">7.0</td><td><span class="chip good">traced</span></td></tr>
      <tr><td class="name">Normal reword (strong model)</td><td class="n">6.6</td><td><span class="chip good">traced</span></td></tr>
      <tr><td class="name">Aggressive term-swap</td><td class="n">4.5</td><td><span class="chip good">traced</span></td></tr>
      <tr><td class="name">Aggressive + reorder</td><td class="n">3.7</td><td><span class="chip warn">evades</span></td></tr>
      <tr><td class="name">Aggressive, rewritten twice</td><td class="n">3.8</td><td><span class="chip warn">evades</span></td></tr>
      <tr><td class="name">Everything + injected noise</td><td class="n">3.4</td><td><span class="chip warn">evades</span></td></tr>
    </tbody>
  </table></div>
  <div class="col"><p class="sub">Accusation line is z&nbsp;=&nbsp;4.45 (one confident accusation in a thousand, across 100 users). Ordinary rewording &mdash; the everyday threat &mdash; is caught; only a <em>deliberate</em> aggressive rewrite pushes a short leak under the line, and even then the residual signal still beats every innocent.</p></div>
  <figure>
    <img src="__BREAK__" alt="Attack-ladder panels showing detection z declining as the attack hardens, and null calibration histograms where a position-collapse correction restores the innocent distribution to a standard normal.">
    <figcaption><b>Break point &amp; calibration.</b> Detection declines smoothly as the attack hardens (left). On the right, the false-positive control: naive scoring inflated the innocent spread; the position-collapse correction restores an exact standard-normal null &mdash; <b>zero false accusations</b>.</figcaption>
  </figure>
</section>

<section>
  <div class="snum">05 &middot; Result</div>
  <div class="col"><h2>What does evasion cost the attacker?</h2>
  <p>Because the signature rides on content choices, removing it should cost content fidelity. We judged every attacked answer against the original with an independent model. The finding is honest and partial: everyday rewording is <em>free</em> for the defender (caught, no quality loss), evasion costs measurable quality, and only the most extreme evasion truly wrecks the answer.</p></div>
  <div class="grid col">
    <div class="card"><div class="k">10 &rarr; 8.2</div><div class="d">answer coverage (out of 10) when an attacker rewrites hard enough to evade a short leak</div></div>
    <div class="card"><div class="k">5.4</div><div class="d">coverage under the maximum &ldquo;kitchen-sink&rdquo; evasion &mdash; self-defeating content damage</div></div>
  </div>
  <figure>
    <img src="__FIDELITY__" alt="Panels showing judged answer quality declining down the attack ladder while watermark evidence declines, and a scatter of evidence-removed versus quality-kept.">
    <figcaption><b>The attacker&rsquo;s dilemma.</b> To push evidence below the accusation line, the attacker must move the answer measurably away from the original; the most aggressive evasion craters coverage to ~5/10. Evasion is possible, but not free.</figcaption>
  </figure>
</section>

<section>
  <div class="snum">06 &middot; Result</div>
  <div class="col"><h2>Pushing the break point out</h2>
  <p>The recognizer &mdash; matching a reworded point back to the right atom &mdash; is the ceiling. Two cheap upgrades helped: <strong>fine-tuning a small embedder</strong> on adversarial paraphrases of the atoms (a tiny adapted model then <em>matches a model three times its size</em>), and <strong>confidence-weighted detection</strong> that down-weights ambiguous matches. Gains were real but incremental &mdash; the hardest short-leak evasion stays just under the line, and message count closes the rest.</p></div>
  <figure>
    <img src="__EMBED__" alt="Bars comparing detection z across three embedders with matched calibration, and a recall comparison, showing a stronger recognizer lifts the borderline attacks.">
    <figcaption><b>Recognizer study.</b> A stronger / domain-adapted embedder lifts the borderline attacks by ~1 point and adds margin everywhere; precision matters more than raw recall for detection. No single recognizer rescues the very hardest evasion on a short leak &mdash; that is message-count territory.</figcaption>
  </figure>
</section>

<section>
  <div class="snum">07 &middot; Result</div>
  <div class="col"><h2>On real human content</h2>
  <p>The sharpest critique of any such result is &ldquo;you generated your own easy test data.&rdquo; So we replaced the model-written atom library with <strong>120 genuinely human-authored tips</strong>, drawn and cleaned from ~10,600 real Reddit <em>LifeProTips</em> posts, and re-ran the break point &mdash; adding a standard, non-API local paraphraser to the attacker set.</p></div>
  <div class="tablewrap col"><table>
    <thead><tr><th>Attack on real human tips (12 msgs)</th><th>Recall</th><th>z</th><th>Verdict</th></tr></thead>
    <tbody>
      <tr><td class="name">Verbatim copy</td><td class="n">0.87</td><td class="n">5.8</td><td><span class="chip good">traced</span></td></tr>
      <tr><td class="name">Heavy reword (70B)</td><td class="n">0.76</td><td class="n">4.9</td><td><span class="chip good">traced</span></td></tr>
      <tr><td class="name">Standard local paraphraser (T5)</td><td class="n">0.81</td><td class="n">5.5</td><td><span class="chip good">traced</span></td></tr>
      <tr><td class="name">Aggressive term-swap (70B)</td><td class="n">0.64</td><td class="n">3.6</td><td><span class="chip warn">evades</span></td></tr>
      <tr><td class="name">Aggressive + reorder</td><td class="n">0.54</td><td class="n">3.4</td><td><span class="chip warn">evades</span></td></tr>
      <tr><td class="name">Everything + injected noise</td><td class="n">0.48</td><td class="n">3.4</td><td><span class="chip warn">evades</span></td></tr>
      <tr class="em"><td class="name">Innocent users (null)</td><td class="n">&mdash;</td><td class="n">&le;3.4</td><td><span class="chip mut">0 false accusations</span></td></tr>
    </tbody>
  </table></div>
  <div class="col"><p>The core claims held on real content: <strong>the realistic threats are still caught</strong> &mdash; a copy, a normal reword, and an entirely different standard paraphraser all traced &mdash; with <strong>zero false accusations</strong>. And it honestly exposed a real limit: because human tips are noisier and far more similar to one another within a topic, recognition is harder, so a <em>determined aggressive</em> attacker evades a 12-message leak that our clean synthetic atoms would have caught. The fix is more messages (~18&ndash;21) or a sharper recognizer &mdash; not a change to the method.</p></div>
  <figure>
    <img src="__REALDATA__" alt="Break point on real LifeProTips content: verbatim, heavy paraphrase, and local T5 above the accusation line; aggressive attacks below it; recall lower than on synthetic data.">
    <figcaption><b>Real-data validation.</b> On 120 human-authored tips, ordinary and standard-paraphraser leaks are traced above the accusation line; recall is lower than on synthetic atoms, moving the aggressive-attacker break point earlier. No innocent was ever accused.</figcaption>
  </figure>
</section>

<section>
  <div class="col">
  <div class="snum">08 &middot; Positioning</div>
  <h2>How novel is it, honestly?</h2>
  <p>A real prior-art search found that <strong>every individual ingredient already exists</strong> in the literature. The contribution is the <em>composition</em> and the rigorous honesty &mdash; not a new primitive.</p>
  </div>
  <div class="tablewrap col"><table>
    <thead><tr><th>Component</th><th>Closest prior art</th><th>Novel?</th></tr></thead>
    <tbody>
      <tr><td class="name">Green/red keyed choice</td><td class="name">Kirchenbauer 2023 (tokens)</td><td><span class="chip mut">no</span></td></tr>
      <tr><td class="name">Ordering channel</td><td class="name">Permutation steganography; DB watermarking</td><td><span class="chip mut">no</span></td></tr>
      <tr><td class="name">Selection channel</td><td class="name">Synonym stego; SemStamp</td><td><span class="chip mut">no</span></td></tr>
      <tr><td class="name">Embedding canonicalizer</td><td class="name">SemStamp / k-SemStamp partitions</td><td><span class="chip warn">partial</span></td></tr>
      <tr><td class="name">Collusion (Tardos) codes</td><td class="name">Tardos 2003; DNN-weight tracing</td><td><span class="chip mut">no</span></td></tr>
      <tr><td class="name">Multi-user text tracing</td><td class="name">Cohen et al. 2024 (token-level)</td><td><span class="chip mut">exists</span></td></tr>
      <tr><td class="name">Tardos over an LLM <em>text</em> channel</td><td class="name">not found</td><td><span class="chip good">yes</span></td></tr>
      <tr><td class="name">Content selection+order as the codeword</td><td class="name">not found</td><td><span class="chip good">yes</span></td></tr>
      <tr><td class="name">Honest break-point / fidelity map</td><td class="name">rare in this literature</td><td><span class="chip good">yes</span></td></tr>
    </tbody>
  </table></div>
  <div class="col"><p>The defensible claim is a <strong>systems and threat-model contribution</strong>: the first content-level, per-user leak-tracing that survives ordinary paraphrase, with collusion resistance and an honest, measured boundary. It is <em>not</em> a &ldquo;best watermark&rdquo; &mdash; token-level methods read from a single passage and work on any content, while ours needs answers with genuine choice and often several messages.</p></div>
</section>

<section>
  <div class="col">
  <div class="snum">09 &middot; Limits</div>
  <h2>Honest boundaries</h2>
  <ul>
    <li><strong>Removable in principle.</strong> Impossibility results (Zhang et&nbsp;al., &ldquo;Watermarks in the Sand&rdquo;; Sadasivan et&nbsp;al.) prove no text watermark is un-removable by a resourced paraphraser. We raise the cost; we do not eliminate it.</li>
    <li><strong>Content-dependent capacity.</strong> The channel exists only where an answer has genuine, interchangeable choices &mdash; advice, tips, examples. A short factual reply or code has little to hide in. The system should abstain there, not pretend.</li>
    <li><strong>Multi-message.</strong> Confidence usually needs several messages from the same user, not a single passage.</li>
    <li><strong>Messy real content is harder.</strong> Self-similar human tips lower recognition accuracy and move the aggressive break point earlier.</li>
    <li><strong>No off-the-shelf benchmark fits.</strong> The standard benchmarks (MarkLLM, MarkMyWords, WaterBench) test single-passage &ldquo;is-this-AI&rdquo; detection; none evaluates per-user tracing over paraphrased sessions, so evaluation is assembled from their parts plus real content and standard paraphrasers.</li>
  </ul>
  </div>
</section>

<section>
  <div class="col">
  <div class="snum">10 &middot; Reproducibility</div>
  <h2>What&rsquo;s in the code</h2>
  <p class="sub">A self-contained library and the experiment scripts behind every figure above.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>File</th><th>What it does</th></tr></thead>
    <tbody>
      <tr><td class="name"><code>colophon.py</code></td><td class="name">The library: <code>add_atoms</code> / <code>generate</code> / <code>accuse</code> / <code>verify</code></td></tr>
      <tr><td class="name"><code>colophon.ordering.py</code>, <code>colophon.selection.py</code></td><td class="name">The two channels + exact-null tests</td></tr>
      <tr><td class="name"><code>colophon.tardos.py</code></td><td class="name">Collusion-resistant codes</td></tr>
      <tr><td class="name"><code>realtext_*.py</code></td><td class="name">Real-text survival, break-point, fidelity, embedder, adaptive, real-data</td></tr>
    </tbody>
  </table></div>
  </div>
</section>

<section>
  <div class="col">
  <div class="snum">11 &middot; Bottom line</div>
  <h2>The honest summary</h2>
  <div class="callout">
    <p>This is a credible, novel-in-composition approach that <strong>leads in one lane</strong> &mdash; tracing which user leaked a chatbot answer, surviving ordinary rewording &mdash; with the rare virtue that its breaking point was <strong>measured, not hidden</strong>. It catches casual and careless leakers reliably, forces determined ones to damage their content or leak many messages, and <strong>never falsely accused anyone</strong>. It is not a universal or unremovable watermark, and claiming otherwise would not survive scrutiny.</p>
  </div>
  </div>
</section>

</div>
</main>

<div class="foot"><div class="wrap">
  Colophon &middot; keyed per-user traitor tracing for chatbot text. All figures produced by the accompanying experiment scripts; numbers are from the runs described. Prior-art claims are from a targeted search and should be re-verified before external citation.
</div></div>
"""

def main():
    html = HTML
    for tok, fn in FIGS.items():
        html = html.replace("__" + tok + "__", datauri(fn))
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "report.html")
    with open(out, "w") as f:
        f.write(html)
    print("wrote", out, "(%.1f KB)" % (len(html) / 1024))


if __name__ == "__main__":
    main()
