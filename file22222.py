import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve

st.set_page_config(page_title="Cancer Gene Expression Explorer", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .block-container {padding-top: 3.8rem; padding-bottom: 1rem;}
    [data-testid="stVerticalBlock"] {gap: .6rem;}
    [data-testid="stMain"] hr {margin: .5rem 0;}
    [data-testid="stMain"] .stButton > button {padding: .15rem .5rem; min-height: 0; font-size: .85rem;}
    [data-testid="stMain"] h2, [data-testid="stMain"] h3 {font-size: 1.05rem !important; margin: .2rem 0 .3rem 0 !important; padding: 0 !important;}
    [data-testid="stMain"] h4 {font-size: .95rem !important; margin: .2rem 0 !important;}
    [data-testid="stMetric"] {background: rgba(46,116,181,0.12); border: 1px solid rgba(46,116,181,0.35);
        padding: 6px 12px; border-radius: 10px;}
    [data-testid="stMetricValue"] {font-size: 1.25rem;}
    [data-testid="stMetricLabel"] {font-size: .8rem;}
    button[data-baseweb="tab"] {font-size: 15px; padding: 8px 12px;}
    div[role="dialog"] button[data-baseweb="tab"] {padding: 10px 14px;}
    div[role="dialog"] button[data-baseweb="tab"] p {font-size: 1.35rem !important; font-weight: 600;}
    .st-key-pop_tree button p {font-size: 1.4rem !important;}
    .st-key-pop_tree button {padding: .4rem 1rem !important;}
    .hero {padding:12px 14px;border-radius:12px;background:linear-gradient(90deg,#1F3864,#2E74B5);color:white;margin-bottom:10px}
    .hero .t {font-size:17px;font-weight:700;line-height:1.25}
    .hero .s {font-size:12px;opacity:.92;margin-top:4px}
    .hero .n {font-size:11px;opacity:.8;margin-top:8px;line-height:1.5}
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    """
    <div class="hero">
      <div class="t">🧬 Cancer Gene Expression Explorer</div>
      <div class="s">Differentially expressed genes, apoptosis, mutations and cancer vs healthy prediction. New: identification, alignment and abundance of all organisms</div>
      <div class="n">Hira Afzal (SP23-BSI-020)<br>Hamna Nasim (SP23-BSI-017)<br>Namra Munir Khokhar (SP23-BSI-040)<br>COMSATS University Islamabad</div>
    </div>
    """,
    unsafe_allow_html=True,
)

def show_fig(fig, dpi=100):
    """Show a figure at its real (small) size. Rendered here at dpi=100, because st.pyplot uses dpi=200 and looks twice as big.
    The image also gets Streamlit's own fullscreen button (hover over it)."""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    st.image(buf)


PROTEIN_INFO = {
    "TP53": "p53, tumour suppressor; can trigger apoptosis",
    "BAX": "BAX, pro-apoptotic BCL-2 family protein",
    "BCL2": "BCL-2, anti-apoptotic protein",
    "CASP3": "Caspase-3, executes apoptosis",
    "MYC": "MYC, transcription factor driving cell growth",
    "EGFR": "Epidermal growth factor receptor, growth signalling",
    "GAPDH": "Housekeeping enzyme (glycolysis)",
    "ACTB": "Beta-actin, housekeeping structural protein",
    "VEGFA": "VEGF-A, promotes blood vessel growth",
    "CDKN1A": "p21, cell cycle inhibitor",
    "BIRC5": "Survivin, inhibitor of apoptosis",
    "MCL1": "MCL-1, anti-apoptotic BCL-2 family protein",
    "BCL2L1": "BCL-xL, anti-apoptotic protein",
    "CASP8": "Caspase-8, starts death-receptor apoptosis",
    "CASP9": "Caspase-9, starts mitochondrial apoptosis",
}
PRO = {"TP53", "BAX", "BAK1", "CASP3", "CASP6", "CASP7", "CASP8", "CASP9", "BID", "BBC3", "FAS", "BAD", "BCL2L11", "APAF1", "CYCS", "DIABLO", "PMAIP1", "FADD"}
ANTI = {"BCL2", "BCL2L1", "MCL1", "XIAP", "BIRC5", "BIRC2", "BIRC3"}
REAL_FILE = "breast_cancer_gse42568.csv"

# ---- annotation colours
COL_PRO, COL_ANTI, COL_UP, COL_DOWN, COL_NS = "#198754", "#7b2cbf", "#d62728", "#1f77b4", "#6c757d"


def ann_color(g):
    """Colour of a gene label: pro-apoptotic green, anti-apoptotic purple, otherwise up red / down blue / not significant grey."""
    if g in PRO:
        return COL_PRO
    if g in ANTI:
        return COL_ANTI
    try:
        d = str(result.loc[g, "direction"])
    except Exception:
        return COL_NS
    return COL_UP if d.startswith("up") else COL_DOWN if d.startswith("down") else COL_NS


_CELL = {"pro-apoptotic": "#d1e7dd;color:#0f5132", "anti-apoptotic": "#e9d8fd;color:#553c9a", "promote": "#d1e7dd;color:#0f5132",
         "inhibit": "#f8d7da;color:#842029", "unknown": "#e9ecef;color:#495057", "not significant": "#e9ecef;color:#495057"}
_KING = {"Bacteria": "#1f77b4", "Archaea": "#9467bd", "Fungi": "#2ca02c", "Plant": "#17a589", "Animal": "#e67e22",
         "Protist": "#d63384", "Virus": "#8c564b", "Unknown": "#7f7f7f"}


def _cell_style(v):
    s = str(v)
    if s.startswith("up in") or s.startswith("more abundant"):
        return "background-color:#f8d7da;color:#842029;font-weight:600"
    if s.startswith("down in") or s.startswith("less abundant"):
        return "background-color:#cfe2ff;color:#084298;font-weight:600"
    if s in _CELL:
        return f"background-color:{_CELL[s]};font-weight:600"
    if s in _KING:
        return f"background-color:{_KING[s]};color:white;font-weight:600"
    return ""


def style_table(df):
    """Coloured annotations in tables (direction, role, kingdom, protein). Very large tables stay plain (Streamlit limit)."""
    if df.shape[0] * df.shape[1] > 50000:
        return df
    sty = df.style
    fn = sty.map if hasattr(sty, "map") else sty.applymap
    sty = fn(_cell_style)
    if "protein" in df.columns:
        sty = sty.apply(lambda col: [f"color:{ann_color(g)};font-weight:600" if v else "" for g, v in zip(col.index, col)], subset=["protein"])
    return sty


def make_demo_mutations(df, seed=42):
    """SIMULATED practice mutations (not real). Cancer samples get more mutations than healthy ones."""
    rng = np.random.default_rng(seed)
    rates = {"PIK3CA": (0.30, 0.01), "TP53": (0.30, 0.01), "CDH1": (0.10, 0.0), "GATA3": (0.10, 0.0),
             "MAP3K1": (0.08, 0.0), "PTEN": (0.05, 0.0), "AKT1": (0.04, 0.0), "KRAS": (0.02, 0.0)}
    types = ["missense", "nonsense", "frameshift", "splice"]
    is_case = ~df["label"].astype(str).str.lower().isin(["healthy", "normal", "control"])
    rows = []
    for smp, case_flag in zip(df.index, is_case):
        for g, (p_case, p_ctrl) in rates.items():
            if rng.random() < (p_case if case_flag else p_ctrl):
                rows.append((smp, g, rng.choice(types, p=[0.6, 0.15, 0.15, 0.1])))
    return pd.DataFrame(rows, columns=["sample", "gene", "mutation_type"])

GSE_MUT_FILE = "gse42568_mutations_simulated.csv"   # your practice mutation file (sample, gene, mutation_type)

# ------------------------------------------------------------------ pathways, sequences, variants
PROLIF = {"MKI67": "promote", "PCNA": "promote", "TOP2A": "promote", "MCM2": "promote", "MYC": "promote",
          "EGFR": "promote", "ERBB2": "promote", "KRAS": "promote", "PIK3CA": "promote", "AKT1": "promote",
          "MTOR": "promote", "VEGFA": "promote", "FOXM1": "promote", "TYMS": "promote", "PTEN": "inhibit"}
CYCLE = {"CCND1": "promote", "CCNE1": "promote", "CCNA2": "promote", "CCNB1": "promote", "CDK1": "promote",
         "CDK2": "promote", "CDK4": "promote", "CDK6": "promote", "E2F1": "promote", "PLK1": "promote",
         "AURKA": "promote", "AURKB": "promote", "CDC20": "promote", "MDM2": "promote", "CDKN1A": "inhibit",
         "CDKN1B": "inhibit", "CDKN2A": "inhibit", "RB1": "inhibit", "TP53": "inhibit", "CHEK2": "inhibit", "ATM": "inhibit"}

_B = "TCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {a + b + c: _AA[16 * i + 4 * j + k] for i, a in enumerate(_B) for j, b in enumerate(_B) for k, c in enumerate(_B)}


@st.cache_data(show_spinner="Loading sequence from Ensembl...", ttl=3600)
def _fetch_cds_ok(symbol):
    """Raises on failure, so a failed download is NOT cached (before, one failure blocked the gene for 1 hour)."""
    import time
    import requests
    base = "https://rest.ensembl.org"
    last = "unknown error"
    for attempt in range(3):
        try:
            r = requests.get(f"{base}/lookup/symbol/homo_sapiens/{symbol}", params={"expand": 1},
                             headers={"Content-Type": "application/json", "User-Agent": "cancer-expression-explorer"}, timeout=30)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 1)))
                last = "Ensembl is busy (rate limit), try again in a moment"
                continue
            r.raise_for_status()
            trs = [t for t in r.json().get("Transcript", []) if t.get("Translation")]
            canon = [t for t in trs if t.get("is_canonical") == 1] or trs
            if not canon:
                raise ValueError("no protein-coding transcript found")
            tid = canon[0]["id"]
            q = requests.get(f"{base}/sequence/id/{tid}", params={"type": "cds"},
                             headers={"Content-Type": "text/plain", "User-Agent": "cancer-expression-explorer"}, timeout=30)
            q.raise_for_status()
            return q.text.strip().upper(), tid
        except ValueError:
            raise
        except Exception as e:
            last = str(e)
            time.sleep(1)
    raise RuntimeError(last)


def fetch_cds(symbol):
    """Reference coding sequence (CDS) of the canonical human transcript, from the Ensembl REST service."""
    try:
        cds, tid = _fetch_cds_ok(symbol)
        return cds, tid, None
    except Exception as e:
        return None, None, str(e)


@st.cache_data(show_spinner=False, ttl=86400)
def _fetch_known_variants_ok(symbol):
    import requests
    base = "https://rest.ensembl.org"
    hdr = {"Content-Type": "application/json", "User-Agent": "cancer-expression-explorer"}
    r = requests.get(f"{base}/lookup/symbol/homo_sapiens/{symbol}", headers=hdr, timeout=30)
    r.raise_for_status()
    gi = r.json()
    region = f"{gi['seq_region_name']}:{gi['start']}-{gi['end']}"
    q = requests.get(f"{base}/overlap/region/human/{region}", headers=hdr, timeout=60,
                     params={"feature": "variation", "variant_set": "ClinVar"})
    q.raise_for_status()
    rows = []
    for v in q.json():
        rows.append({"rsID": v.get("id"), "chromosome": v.get("seq_region_name"), "position": v.get("start"),
                     "alleles": "/".join(v.get("alleles", [])), "effect": v.get("consequence_type"),
                     "clinical significance": ", ".join(v.get("clinical_significance", []) or [])})
    return pd.DataFrame(rows)


def fetch_known_variants(symbol):
    try:
        return _fetch_known_variants_ok(symbol), None
    except Exception as e:
        return None, str(e)


def apply_variants(cds, gm):
    """Apply single-base substitutions (CDS position, ref, alt) per patient. Indels are not handled."""
    seqs, rows, notes = {}, [], []
    for smp, grp in gm.groupby("sample"):
        s = list(cds)
        for _, v in grp.iterrows():
            try:
                pos, ref, alt = int(v["position"]), str(v["ref"]).upper(), str(v["alt"]).upper()
            except Exception:
                notes.append(f"{smp}: unreadable variant row")
                continue
            if 1 <= pos <= len(cds) and ref in ("N", "", "NAN"):   # simulated file: take the real reference base
                ref = cds[pos - 1]
                if alt == ref or alt not in "ACGT":
                    alt = "ACGT"[("ACGT".index(ref) + 1 + pos % 3) % 4]
            if not (1 <= pos <= len(cds)) or len(ref) != 1 or len(alt) != 1 or cds[pos - 1] != ref:
                notes.append(f"{smp}: position {pos} ref {ref} does not match the reference CDS, skipped")
                continue
            s[pos - 1] = alt
            ci = (pos - 1) // 3
            c_ref = cds[ci * 3: ci * 3 + 3]
            c_alt = list(c_ref)
            c_alt[(pos - 1) % 3] = alt
            c_alt = "".join(c_alt)
            a1, a2 = CODON.get(c_ref, "?"), CODON.get(c_alt, "?")
            effect = "synonymous" if a1 == a2 else "nonsense (stop gained)" if a2 == "*" else "stop lost" if a1 == "*" else "missense"
            rows.append({"patient": smp, "position": pos, "change": f"{ref}>{alt}", "codon": f"{c_ref}>{c_alt}",
                         "amino acid": f"{a1}{ci + 1}{a2}", "effect": effect})
        seqs[smp] = "".join(s)
    return seqs, pd.DataFrame(rows), notes


def aln_html(ref, seqs, groups, width=60):
    """Alignment as HTML: reference on top, patients below, differences in red, * = identical in all rows."""
    import html
    names = ["Reference"] + [f"{i} ({groups.get(i, '')})" for i in seqs]
    rows = [ref] + list(seqs.values())
    pad = max(len(n) for n in names)
    out = []
    for st0 in range(0, len(ref), width):
        seg = [r[st0:st0 + width] for r in rows]
        out.append(f"{'':<{pad}}  {st0 + 1}")
        for n, sgm in zip(names, seg):
            cells = "".join(f'<span style="background:#c0392b;color:#fff">{c}</span>' if (n != "Reference" and c != seg[0][k]) else c
                            for k, c in enumerate(sgm))
            out.append(f"{html.escape(n.ljust(pad))}  {cells}")
        if len(rows) > 1:
            out.append(f"{'':<{pad}}  " + "".join("*" if all(r[k] == seg[0][k] for r in seg) else " " for k in range(len(seg[0]))) + "&#8203;")
        out.append("&#8203;")  # never a truly blank line: a blank line ends the HTML block in st.markdown
    return '<div style="overflow-x:auto"><pre style="font-size:12px;line-height:1.35">' + "\n".join(out) + "</pre></div>"



def pair_html(seq, ref=None, width=60):
    """One sequence as numbered HTML lines. If ref is given, bases that differ from it are red."""
    out = []
    for i in range(0, len(seq), width):
        seg = seq[i:i + width]
        cells = "".join(f'<span style="background:#c0392b;color:#fff">{c}</span>' if (ref is not None and i + k < len(ref) and c != ref[i + k]) else c
                        for k, c in enumerate(seg))
        out.append(f"{i + 1:>5}  {cells}")
    return '<div style="overflow-x:auto"><pre style="font-size:12px;line-height:1.35">' + "\n".join(out) + "</pre></div>"


def to_fasta(entries):
    out = []
    for h, s in entries:
        out.append(">" + h)
        out += [s[i:i + 70] for i in range(0, len(s), 70)]
    return "\n".join(out) + "\n"


TREE_SPECIES = {"pan_troglodytes": "Chimpanzee", "macaca_mulatta": "Macaque", "mus_musculus": "Mouse",
                "rattus_norvegicus": "Rat", "canis_lupus_familiaris": "Dog", "bos_taurus": "Cow",
                "gallus_gallus": "Chicken", "xenopus_tropicalis": "Frog", "danio_rerio": "Zebrafish"}


@st.cache_data(show_spinner="Loading orthologs from Ensembl and measuring distances...", ttl=3600)
def _species_tree_data(symbol):
    """Human protein + orthologs from Ensembl -> distance matrix. One small request per species (a single big
    request often gives a 500 error). Raises on failure, so failures are not cached. Needs no extra library."""
    import time
    import requests
    from concurrent.futures import ThreadPoolExecutor
    hdr = {"Content-Type": "application/json", "User-Agent": "cancer-expression-explorer"}

    def short(e):
        resp = getattr(e, "response", None)
        return f"HTTP {resp.status_code}" if resp is not None else type(e).__name__

    def one(sp, aligned):
        last = "error"
        for attempt in range(2):
            try:
                r = requests.get(f"https://rest.ensembl.org/homology/symbol/homo_sapiens/{symbol}",
                                 params={"type": "orthologues", "sequence": "protein", "aligned": aligned, "target_species": sp},
                                 headers=hdr, timeout=40)
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("Retry-After", 1)))
                    last = "HTTP 429"
                    continue
                r.raise_for_status()
                data = r.json().get("data", [])
                for h in (data[0].get("homologies", []) if data else []):
                    if h["target"]["species"] == sp:
                        return h["source"]["align_seq"], h["target"]["align_seq"]
                return None                      # this species simply has no ortholog
            except Exception as e:
                last = short(e)
                time.sleep(1)
        raise RuntimeError(last)

    def job(sp):
        try:
            return sp, one(sp, 1), 1, None       # Ensembl's own alignment
        except Exception:
            try:
                return sp, one(sp, 0), 0, None   # plain sequence, if the alignment request fails
            except Exception as e:
                return sp, None, 0, str(e)

    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(job, TREE_SPECIES))
    human, entries = None, {}
    for sp, res, mode, err in out:
        if not res:
            continue
        src, tgt = res
        raw = src.replace("-", "")
        if human is None:
            human = raw
        entry = {"raw": tgt.replace("-", ""), "col": None}
        if mode == 1 and raw == human:
            entry["col"] = "".join(t for a, t in zip(src, tgt) if a != "-")   # project onto human positions
        entries[TREE_SPECIES[sp]] = entry
    if human is None or len(entries) < 2:
        errs = [e for *_, e in out if e]
        if errs:
            raise RuntimeError(f"Ensembl is not answering right now ({errs[0]}). Wait a minute and press Try again.")
        raise ValueError("fewer than 3 sequences (human + orthologs) found for this gene")
    names = ["Human"] + list(entries)
    n = len(names)
    D = np.zeros((n, n))
    if all(e["col"] is not None for e in entries.values()):
        method = "alignment"
        arr = np.array([list(human)] + [list(e["col"]) for e in entries.values()])
        for x in range(n):
            for y in range(x):
                both = (arr[x] != "-") & (arr[y] != "-")
                nb = int(both.sum())
                D[x, y] = D[y, x] = round(1 - ((arr[x] == arr[y]) & both).sum() / nb, 4) if nb >= 20 else 1.0
    else:
        method = "k-mer"                         # alignment-free fallback: shared 3-letter words
        ks = [{q[k:k + 3] for k in range(len(q) - 2)} for q in [human] + [e["raw"] for e in entries.values()]]
        for x in range(n):
            for y in range(x):
                u = len(ks[x] | ks[y])
                D[x, y] = D[y, x] = round(1 - len(ks[x] & ks[y]) / u, 4) if u else 1.0
    return names, D.tolist(), method


def _neighbor_joining(names, D):
    """Neighbor-joining tree (nested dicts), rooted on the most distant leaf group. No external library needed."""
    D = np.array(D, dtype=float)
    nodes = [{"name": nm, "kids": []} for nm in names]
    while len(nodes) > 3:
        n = len(nodes)
        r = D.sum(axis=1)
        Q = (n - 2) * D - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        i, j = np.unravel_index(np.argmin(Q), Q.shape)
        dij = D[i, j]
        li = max(0.5 * dij + (r[i] - r[j]) / (2 * (n - 2)), 0.0)
        lj = max(dij - li, 0.0)
        new = {"name": "", "kids": [(nodes[i], li), (nodes[j], lj)]}
        d_new = 0.5 * (D[i] + D[j] - dij)
        keep = [k for k in range(n) if k not in (i, j)]
        D2 = np.zeros((len(keep) + 1, len(keep) + 1))
        D2[:-1, :-1] = D[np.ix_(keep, keep)]
        D2[-1, :-1] = D2[:-1, -1] = d_new[keep]
        nodes = [nodes[k] for k in keep] + [new]
        D = D2
    # three groups left: join them in a centre node, then root the tree at the midpoint of the longest path
    l = [max((D[x, y] + D[x, z] - D[y, z]) / 2, 0.0) for x, y, z in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
    return _midpoint_root({"name": "", "kids": [(nodes[0], l[0]), (nodes[1], l[1]), (nodes[2], l[2])]})


def _midpoint_root(tree):
    """Re-root an unrooted tree at the midpoint of its longest leaf-to-leaf path."""
    adj, name = {}, {}

    def add(node):
        nid = len(name)
        name[nid] = node["name"]
        adj[nid] = []
        for kid, length in node["kids"]:
            cid = add(kid)
            adj[nid].append((cid, length))
            adj[cid].append((nid, length))
        return nid

    add(tree)
    leaves = [i for i in adj if len(adj[i]) == 1]

    def walk(src):
        dist, prev, stack = {src: 0.0}, {src: None}, [src]
        while stack:
            u = stack.pop()
            for v, length in adj[u]:
                if v not in dist:
                    dist[v], prev[v] = dist[u] + length, u
                    stack.append(v)
        return dist, prev

    total, a, b = -1.0, leaves[0], leaves[-1]
    for x in leaves:
        dx, _ = walk(x)
        for y in leaves:
            if dx[y] > total:
                total, a, b = dx[y], x, y
    d, prev = walk(a)
    half = total / 2
    q = b
    while prev[q] is not None and d[prev[q]] > half:
        q = prev[q]
    p = prev[q]

    def build(u, par):
        return {"name": name[u], "kids": [(build(v, u), length) for v, length in adj[u] if v != par]}

    return {"name": "", "kids": [(build(p, q), max(half - d[p], 0.0)), (build(q, p), max(d[q] - half, 0.0))]}


def _draw_tree(root, title, xlabel, orient="Left → Right", scale=1.0, leaf_colors=None, legend=None):
    """Draw a tree with matplotlib. orient: 'Left → Right', 'Right → Left' or 'Top → Bottom'. scale: size factor."""
    segs, labels, ys = [], [], []

    def layout(node, x0):
        if not node["kids"]:
            y = len(ys)
            ys.append(y)
            labels.append((x0, y, node["name"]))
            return y
        cys = []
        for kid, length in node["kids"]:
            cy = layout(kid, x0 + length)
            segs.append(((x0, x0 + length), (cy, cy)))
            cys.append(cy)
        segs.append(((x0, x0), (min(cys), max(cys))))
        return sum(cys) / len(cys)

    layout(root, 0.0)
    n = len(labels)
    dmax = max(d for d, _, _ in labels) or 1.0
    fs = lambda base: base * scale ** 0.8
    if orient.startswith("Top"):
        fig, ax = plt.subplots(figsize=((0.5 * n + 1.8) * scale, 4.4 * scale))
        for ds, ps in segs:
            ax.plot(ps, ds, color="black", lw=1.2 * scale ** 0.5, solid_capstyle="round")
        for d, pos, nm in labels:
            ax.text(pos, d + dmax * 0.03, nm, rotation=90, ha="center", va="top", fontsize=fs(9), color=(leaf_colors or {}).get(nm, "black"))
        ax.set_ylim(dmax * 1.55, -dmax * 0.03)       # root at the top, scale on the left side
        ax.set_xlim(-0.8, n - 0.2)
        ax.set_xticks([])
        ax.set_ylabel(xlabel, fontsize=fs(8))
        ax.tick_params(axis="y", labelsize=fs(8))
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
    else:
        right_to_left = orient.startswith("Right")
        fig, ax = plt.subplots(figsize=(4.8 * scale, (0.27 * n + 1.3) * scale))
        for ds, ps in segs:
            ax.plot(ds, ps, color="black", lw=1.2 * scale ** 0.5, solid_capstyle="round")
        for d, pos, nm in labels:
            ax.text(d + dmax * 0.02, pos, nm, va="center", ha="right" if right_to_left else "left", fontsize=fs(9), color=(leaf_colors or {}).get(nm, "black"))
        ax.set_xlim((dmax * 1.45, -dmax * 0.02) if right_to_left else (-dmax * 0.02, dmax * 1.45))
        ax.set_ylim(n - 0.4, -0.8)
        ax.set_yticks([])
        ax.set_xlabel(xlabel, fontsize=fs(8))
        ax.tick_params(axis="x", labelsize=fs(8))
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    if legend:
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=c, label=l) for l, c in legend.items()], fontsize=fs(8), loc="lower right", frameon=False)
    ax.set_title(title, fontsize=fs(14), fontweight="bold", pad=8)
    show_fig(fig)


def tree_controls(key):
    """Direction of the tree and a size slider (so the graph can be made bigger)."""
    c1, c2 = st.columns([3, 2])
    orient = c1.radio("Tree direction", ["Left → Right", "Right → Left", "Top → Bottom"], horizontal=True, key=f"{key}_dir")
    size = c2.slider("Graph size (%)", 50, 300, 100, 10, key=f"{key}_size")
    return orient, size / 100


def species_tree_ui(g, key="tree"):
    """Phylogenetic tree of one gene's protein across species (human + orthologs from Ensembl)."""
    st.markdown(f"<div style='font-size:28px;font-weight:800;line-height:1.2;margin:0 0 4px 0'>🌳 Phylogenetic tree of {g}</div>", unsafe_allow_html=True)
    st.caption("Evolutionary tree of the human protein and its orthologs in other species (Ensembl). Short branches = very similar, so the gene is well conserved.")
    orient, scale = tree_controls(key)
    try:
        names, D, method = _species_tree_data(g)
        root = _neighbor_joining(names, D)
    except Exception as e:
        st.error(f"Could not build the species tree: {e}")
        st.button("🔄 Try again", key=f"{key}_retry")
        return
    if method == "k-mer":
        st.caption("Ensembl alignments were not available, so distances use shared 3-letter protein words (alignment-free).")
    _draw_tree(root, f"{g}: protein tree", "distance (1 - protein identity)" if method == "alignment" else "distance (1 - shared words)", orient, scale)


def patient_tree_ui(g, cds, seqs, groups, key="ptree"):
    """Tree of the reference and the patients that carry a variant in this gene (differences in the coding sequence)."""
    if not cds or not seqs:
        st.info("A patient tree needs the reference sequence and patients with variants (mutation CSV with position, ref, alt).")
        return
    pats = list(seqs)[:40]
    names = ["Reference"] + [f"{i} ({groups.get(i, '')})" for i in pats]
    rows = [cds] + [seqs[i] for i in pats]
    if len(names) < 3:
        st.info("At least 2 patients with variants are needed to draw a tree.")
        return
    n = len(rows)
    D = np.zeros((n, n))
    for a in range(n):
        for b in range(a):
            D[a, b] = D[b, a] = sum(u != v for u, v in zip(rows[a], rows[b])) / len(cds)
    st.markdown(f"<div style='font-size:28px;font-weight:800;line-height:1.2;margin:0 0 4px 0'>🌳 Patient tree of {g}</div>", unsafe_allow_html=True)
    orient, scale = tree_controls(key)
    _draw_tree(_neighbor_joining(names, D), f"{g}: patient tree", "fraction of bases that differ", orient, scale)


def gene_panel(g, key):
    """Everything about one gene, in 3 small tabs: expression, sequence + alignment (MSA), SNP verdict."""
    role = "pro-apoptotic" if g in PRO else "anti-apoptotic" if g in ANTI else \
        "cell-cycle promoting" if CYCLE.get(g) == "promote" else "cell-cycle inhibiting" if CYCLE.get(g) == "inhibit" else \
        "proliferation promoting" if PROLIF.get(g) == "promote" else "proliferation inhibiting" if PROLIF.get(g) == "inhibit" else "n/a"
    r = result.loc[g]
    info = PROTEIN_INFO.get(g, "")
    _rc = "#198754" if "pro-apoptotic" in role else "#7b2cbf" if "anti-apoptotic" in role else "#e67e22" if "promoting" in role else "#0d6efd" if "inhibiting" in role else "#6c757d"
    st.markdown(f"**{g}** <span style='background:{_rc};color:white;padding:1px 8px;border-radius:10px;font-size:12px'>{role}</span> "
                f"<span style='font-size:13px;color:{ann_color(g)};font-weight:600'>{info}</span>", unsafe_allow_html=True)
    st.caption(f"log2 fold change {r['log2FC']:.2f}  |  adjusted p-value {r['padj']:.3g}  |  {r['direction']}  |  {role}")

    gm = None
    if mutations is not None and {"sample", "gene"}.issubset(mutations.columns):
        gm = mutations[(mutations["gene"].astype(str) == g) & mutations["sample"].isin(sub.index)]
    has_pos = gm is not None and {"position", "ref", "alt"}.issubset(gm.columns)
    groups = sub["group"].to_dict()
    applied = pd.DataFrame()
    cds, seqs = None, {}

    t_expr, t_seq, t_snp, t_tree = st.tabs(["📈 Expression", "🧬 Sequence & MSA", "🔬 SNP check", "🌳 Phylogenetic tree"])

    # ---- expression
    with t_expr:
        e1, e2 = st.columns([2, 3])
        with e1:
            fig, ax = plt.subplots(figsize=(3.0, 2.6))
            bp = ax.boxplot([log_counts.loc[g, ctrl_cols].values, log_counts.loc[g, case_cols].values], patch_artist=True, widths=0.55)
            for patch, col in zip(bp["boxes"], ["steelblue", "firebrick"]):
                patch.set_facecolor(col)
            ax.set_xticks([1, 2])
            ax.set_xticklabels([control, case])
            ax.set_ylabel("log2 expression")
            ax.set_title(g)
            show_fig(fig)
        with e2:
            st.caption("Click a patient row (tick box on the left) to see that patient's sequence next to the reference sequence.")
            pat = pd.DataFrame({"patient": sub.index, "group": sub["group"].values,
                                "log2 expression": log_counts.loc[g, sub.index].values.round(3)}).sort_values(["group", "patient"])
            pat.insert(2, "control", np.where(pat["group"] == control, "Yes", "No"))
            picked = None
            t_case, t_ctrl = st.tabs([f"{case} ({n_case})", f"Control: {control} ({n_control})"])
            for _tab, _grp, _k in ((t_case, case, "c"), (t_ctrl, control, "h")):
                with _tab:
                    _p = pat[pat["group"] == _grp].reset_index(drop=True)
                    try:
                        ev = st.dataframe(_p, hide_index=True, height=220, on_select="rerun", selection_mode="single-row", key=f"{key}_{g}_tbl_{_k}")
                        if ev.selection.rows:
                            picked = _p.loc[ev.selection.rows[0], "patient"]
                    except TypeError:
                        st.dataframe(_p, hide_index=True, height=220)
                        st.caption("This Streamlit version cannot select rows. Update streamlit in requirements.txt.")
        if picked is not None:
            _cds, _tid, _err = fetch_cds(g)
            st.markdown(f"**Patient {picked}** ({groups.get(picked)}) vs **reference** ({g})")
            if _cds is None:
                st.warning(f"Reference sequence could not be loaded from Ensembl ({_err}).")
            else:
                _pseq, _has_var = _cds, False
                if has_pos and len(gm):
                    _s, _rows, _ = apply_variants(_cds, gm[gm["sample"] == picked])
                    if picked in _s:
                        _pseq, _has_var = _s[picked], True
                cL, cR = st.columns(2)
                with cL:
                    st.markdown("Reference (Ensembl)")
                    st.markdown(pair_html(_cds), unsafe_allow_html=True)
                with cR:
                    st.markdown(f"Patient {picked}")
                    st.markdown(pair_html(_pseq, _cds), unsafe_allow_html=True)
                if _has_var:
                    st.caption("Red = base that differs from the reference.")
                else:
                    st.info("No variant is known for this patient, so the patient sequence is the same as the reference. "
                            "GSE42568 is microarray data (expression only) and has no real DNA sequence per patient. Real variants come in the next step.")

    # ---- sequence + alignment (MSA)
    with t_seq:
        st.caption("Reference sequence comes from Ensembl. Patient sequences are built only if a mutation file with position, ref and alt is uploaded. "
                   "The alignment (MSA) is done inside this app, no script to download.")
        cds = None
        if st.checkbox("Load reference sequence from Ensembl (needs internet)", value=True, key=f"{key}_{g}_seq"):
            cds, tid, err = fetch_cds(g)
            if err:
                st.error(f"Could not load the sequence from Ensembl: {err}")
            else:
                st.caption(f"Ensembl canonical transcript {tid}, coding sequence {len(cds)} bp")
        if not cds:
            pasted = st.text_area("Or paste the reference coding sequence here (A/C/G/T)", key=f"{key}_{g}_paste", height=80)
            clean = "".join(ch for ch in pasted.upper() if ch in "ACGT")
            if len(clean) >= 30:
                cds = clean
                st.caption(f"Using the pasted sequence, {len(cds)} bp")
        if cds:
            seqs = {}
            if has_pos and len(gm):
                seqs, applied, notes = apply_variants(cds, gm)
                for n in notes[:5]:
                    st.warning(n)
            show = {i: seqs[i] for i in list(seqs)[:40]}
            if show:
                st.markdown(aln_html(cds, show, groups), unsafe_allow_html=True)
                st.caption(f"Alignment of the reference and {len(show)} patient(s) carrying a variant. Red = differs from the reference. "
                           "Patients not listed have the reference sequence.")
            else:
                st.info("No patient variants for this gene in the data, so there is nothing to align. The reference sequence is shown below.")
                st.markdown(aln_html(cds, {}, groups), unsafe_allow_html=True)
            entries = [(f"{g}_reference", cds)] + [(f"{i}|{groups[i]}|{g}", seqs.get(i, cds)) for i in sub.index] if has_pos else [(f"{g}_reference", cds)]
            try:
                st.download_button("Download sequences (FASTA)", to_fasta(entries), f"{g}_sequences.fasta", key=f"{key}_{g}_fa", on_click="ignore")
            except TypeError:
                st.download_button("Download sequences (FASTA)", to_fasta(entries), f"{g}_sequences.fasta", key=f"{key}_{g}_fa")

    # ---- SNP verdict
    with t_snp:
        st.markdown("**Known variants of this gene (ClinVar, from Ensembl).** These are public gene variants, not variants of these 121 patients.")
        _kv, _kerr = fetch_known_variants(g)
        if _kerr:
            st.error(f"Could not load known variants from Ensembl: {_kerr}")
        elif _kv is None or _kv.empty:
            st.info("No ClinVar variants found for this gene.")
        else:
            st.dataframe(_kv, hide_index=True, height=250)
            st.caption(f"{len(_kv)} ClinVar variants. Source: Ensembl REST (ClinVar variant set).")
        if gm is None:
            st.warning("This data source has no mutation/SNP data, so this cannot be answered here. "
                       "Expression alone can show a gene is up or down, but not which sequence change causes it. "
                       "Upload a mutation CSV (sample, gene, position, ref, alt) to test it.")
        else:
            carriers = set(gm["sample"])
            a = len([x for x in carriers if groups.get(x) == case])
            b = len([x for x in carriers if groups.get(x) == control])
            _, p = stats.fisher_exact([[a, n_case - a], [b, n_control - b]])
            st.write(f"Patients with a variant in **{g}**: {case} **{a}/{n_case}** ({a / n_case * 100:.0f}%), {control} **{b}/{n_control}** ({b / n_control * 100:.0f}%). Fisher exact p = {p:.3g}.")
            if len(applied):
                st.dataframe(applied, hide_index=True, height=200)
                harmful = applied["effect"].isin(["missense", "nonsense (stop gained)", "stop lost"]).any()
            else:
                harmful = None
            if a + b == 0:
                st.success(f"No variant of {g} found in these patients, so a SNP in this gene does not explain the expression change here.")
            elif p < 0.05 and a / n_case > b / n_control:
                st.error(f"Variants in {g} are significantly more common in {case}: a SNP in this gene may be involved." +
                         (" Some change the protein (missense/nonsense)." if harmful else ""))
            else:
                st.info(f"Variants exist in {g}, but they are not significantly enriched in {case}. This data does not show a SNP responsible.")
            st.caption("Association only, not proof of cause. Variants are assumed present in all copies. Insertions and deletions are not handled.")


    # ---- phylogenetic tree
    with t_tree:
        sp_tab, pt_tab = st.tabs(["🌍 Species tree", "🧑 Patient tree"])
        with sp_tab:
            if st.checkbox("Build the species tree (needs internet)", value=True, key=f"{key}_{g}_tree"):
                species_tree_ui(g, f"{key}_{g}_sp")
        with pt_tab:
            patient_tree_ui(g, cds, seqs, groups, f"{key}_{g}_pt")


# Gene details open in a pop-up, so the page stays clean.
if hasattr(st, "dialog"):
    @st.dialog("Gene details", width="large")
    def show_gene(g, key):
        gene_panel(g, key)
else:  # older Streamlit without pop-ups: fall back to an open box
    def show_gene(g, key):
        with st.expander(f"{g} details", expanded=True):
            gene_panel(g, key)


def gene_buttons(genes, key):
    """One small button per gene. A click opens that gene's details in a pop-up."""
    st.markdown("<div style='font-size:34px;font-weight:800;line-height:1.2;margin:8px 0 2px 0'>🔬 Mutations (SNPs)</div>", unsafe_allow_html=True)
    st.caption("Click a gene to open its details (expression, sequence, alignment, SNP check) in a pop-up.")
    per_row = 8
    for start in range(0, len(genes), per_row):
        cols = st.columns(per_row)
        for col, g in zip(cols, genes[start:start + per_row]):
            if col.button(g, key=f"{key}_btn_{g}", use_container_width=True):
                show_gene(g, key)


def popup(label, title, render, key, width="large"):
    """A button that opens render() in a pop-up (falls back to an open box on old Streamlit)."""
    if st.button(label, key=key):
        if hasattr(st, "dialog"):
            st.dialog(title, width=width)(render)()
        else:
            with st.expander(title, expanded=True):
                render()



# ================================================================== ALL-ORGANISMS MODE
KINGDOM_COL = {"Bacteria": "#1f77b4", "Archaea": "#9467bd", "Fungi": "#2ca02c", "Plant": "#17a589",
               "Animal": "#e67e22", "Protist": "#d63384", "Virus": "#8c564b", "Unknown": "#7f7f7f"}
BASE_COL = {"A": "#a5d6a7", "C": "#90caf9", "G": "#ffcc80", "T": "#ef9a9a", "N": "#e0e0e0", "-": "#f5f5f5"}
BLAST_URL = "https://blast.ncbi.nlm.nih.gov/Blast.cgi"
UA = {"User-Agent": "cancer-expression-explorer"}
MAX_SEQS, MAX_LEN = 5000, 3000


def norm_kingdom(text):
    t = str(text).lower()
    for key, kd in (("archae", "Archaea"), ("bacteri", "Bacteria"), ("fung", "Fungi"), ("viridi", "Plant"), ("plant", "Plant"),
                    ("metazoa", "Animal"), ("animal", "Animal"), ("virus", "Virus"), ("protist", "Protist"), ("eukaryot", "Protist")):
        if key in t:
            return kd
    return "Unknown"


def parse_fasta(text):
    """Returns ids, descriptions, cleaned DNA sequences and read counts (from size=/count= in the header, else 1)."""
    import re
    ids, descs, seqs, sizes, cur = [], [], [], [], None
    for line in text.replace("\r", "").split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            head = line[1:].strip()
            parts = head.split(None, 1)
            sid = (parts[0] if parts else f"seq{len(ids) + 1}").split(";")[0]
            base, k = sid, 2
            while sid in ids:
                sid, k = f"{base}_{k}", k + 1
            m = re.search(r"(?:size|count|abundance)=(\d+)", head)
            ids.append(sid)
            descs.append(re.sub(r"(?:size|count|abundance)=\d+;?", "", parts[1] if len(parts) > 1 else "").strip(" ;"))
            sizes.append(int(m.group(1)) if m else 1)
            seqs.append("")
            cur = len(ids) - 1
        elif cur is not None:
            seqs[cur] += line
    out = [(i, d, re.sub("[^ACGTN]", "N", re.sub(r"[\s\-\.\*]", "", s.upper().replace("U", "T"))), z) for i, d, s, z in zip(ids, descs, seqs, sizes)]
    out = [o for o in out if len(o[2]) >= 30]
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out], [o[3] for o in out]


def kmers(s, k=8):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def nw_align(a, b, match=2, mis=-3, gap=-4):
    """Pairwise alignment with free end gaps (good for fragments of different length). Pure numpy, no extra library."""
    A = np.frombuffer(a.encode(), dtype=np.uint8)
    B = np.frombuffer(b.encode(), dtype=np.uint8)
    n, m = len(A), len(B)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    ks = np.arange(m + 1, dtype=np.int32) * gap
    T = np.zeros(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        s = np.where(B == A[i - 1], match, mis).astype(np.int32)
        T[1:] = np.maximum(H[i - 1, :-1] + s, H[i - 1, 1:] + gap)
        H[i] = ks + np.maximum.accumulate(T - ks)
    jr, ic = int(np.argmax(H[n, :])), int(np.argmax(H[:, m]))
    i, j = (n, jr) if H[n, jr] >= H[ic, m] else (ic, m)
    ra, rb = list(reversed(a[i:])), ["-"] * (n - i)
    ra += ["-"] * (m - j)
    rb += list(reversed(b[j:]))
    while i > 0 and j > 0:
        sc = match if A[i - 1] == B[j - 1] else mis
        if H[i, j] == H[i - 1, j - 1] + sc:
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
        elif H[i, j] == H[i - 1, j] + gap:
            ra.append(a[i - 1]); rb.append("-"); i -= 1
        else:
            ra.append("-"); rb.append(b[j - 1]); j -= 1
    ra += list(reversed(a[:i])) + ["-"] * j
    rb += ["-"] * i + list(reversed(b[:j]))
    return "".join(reversed(ra)), "".join(reversed(rb))


@st.cache_data(show_spinner="Aligning all sequences (multiple alignment)...")
def msa_center_star(names, seqs):
    """Multiple sequence alignment: centre-star method (every sequence is aligned to the most central one)."""
    n = len(seqs)
    if n == 1:
        return [seqs[0]]
    ks = [kmers(s, 6) for s in seqs]
    probe = list(range(0, n, max(1, n // 40)))        # compare with ~40 sequences only (keeps it fast for hundreds)
    score = [sum(len(ks[i] & ks[j]) / max(1, min(len(ks[i]), len(ks[j]))) for j in probe if j != i) for i in range(n)]
    c = int(np.argmax(score))
    center, L = seqs[c], len(seqs[c])
    ins_all, base_all, M = {}, {}, [0] * (L + 1)
    for i in range(n):
        if i == c:
            continue
        ca, sa = nw_align(center, seqs[i])
        ins, base, p = {}, [], 0
        for x, y in zip(ca, sa):
            if x == "-":
                ins[p] = ins.get(p, "") + y
            else:
                base.append(y)
                p += 1
        ins_all[i], base_all[i] = ins, base
        for p_, s_ in ins.items():
            M[p_] = max(M[p_], len(s_))
    rows = []
    for i in range(n):
        if i == c:
            parts = ["-" * M[p] + center[p] for p in range(L)] + ["-" * M[L]]
        else:
            parts = [ins_all[i].get(p, "").ljust(M[p], "-") + base_all[i][p] for p in range(L)] + [ins_all[i].get(L, "").ljust(M[L], "-")]
        rows.append("".join(parts))
    return rows


def msa_identity(rows):
    """Pairwise identity (0-1) over the columns where both sequences have a base."""
    arr = np.frombuffer("".join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1)
    gap, n = ord("-"), len(rows)
    ok = arr != gap
    ident = np.eye(n, dtype=np.float32)
    for x in range(1, n):
        both = ok[x] & ok[:x]
        nb = both.sum(axis=1)
        same = ((arr[x] == arr[:x]) & both).sum(axis=1)
        ident[x, :x] = ident[:x, x] = np.where(nb >= 20, same / np.maximum(nb, 1), 0.0)
    return ident


def cluster_otus(ident, thr):
    n = len(ident)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(1, n):
        for j in np.nonzero(ident[i, :i] >= thr)[0]:
            parent[find(i)] = find(int(j))
    names, out = {}, []
    for i in range(n):
        r = find(i)
        names.setdefault(r, f"OTU_{len(names) + 1}")
        out.append(names[r])
    return out


def level_of(idt):
    """Rule of thumb (16S rRNA, Yarza 2014). Other marker genes need other cut-offs."""
    return "species" if idt >= 0.987 else "genus" if idt >= 0.945 else "family" if idt >= 0.865 else "not identified (distant)"


@st.cache_data(show_spinner="Comparing with the reference database...")
def identify_against_refs(q_ids, q_seqs, r_names, r_kings, r_seqs, top=3):
    if not r_seqs:
        return {}
    rk = [kmers(s) for s in r_seqs]
    res = {}
    for qid, q in zip(q_ids, q_seqs):
        qk = kmers(q)
        cand = sorted(range(len(r_seqs)), key=lambda j: -len(qk & rk[j]))[:top]
        best = None
        for j in cand:
            qa, ra = nw_align(q, r_seqs[j])
            nb = sum(1 for x, y in zip(qa, ra) if x != "-" and y != "-")
            idt = sum(1 for x, y in zip(qa, ra) if x == y and x != "-") / nb if nb else 0.0
            cov = nb / len(q)
            if cov < 0.5:                                  # tiny end overlaps are not a real match
                continue
            if best is None or idt * cov > best["identity"] * best["coverage"]:
                best = {"name": r_names[j], "kingdom": r_kings[j], "identity": idt, "coverage": cov}
        res[qid] = best
    return res


def blast_submit(seq, db):
    import re
    import requests
    r = requests.post(BLAST_URL, data={"CMD": "Put", "PROGRAM": "blastn", "DATABASE": db, "QUERY": seq,
                                       "HITLIST_SIZE": 5, "MEGABLAST": "on"}, headers=UA, timeout=60)
    r.raise_for_status()
    m = re.search(r"RID = (\S+)", r.text)
    if not m:
        raise RuntimeError("NCBI did not return a request ID")
    return m.group(1)


def blast_result(rid, wait=300):
    import re
    import time
    import requests
    t0 = time.time()
    while True:
        s = requests.get(BLAST_URL, params={"CMD": "Get", "FORMAT_OBJECT": "SearchInfo", "RID": rid}, headers=UA, timeout=60).text
        m = re.search(r"Status=(\w+)", s)
        status = m.group(1) if m else "UNKNOWN"
        if status == "READY":
            if "ThereAreHits=no" in s:
                return None
            break
        if status in ("FAILED", "UNKNOWN"):
            raise RuntimeError(f"BLAST {status.lower()}")
        if time.time() - t0 > wait:
            raise RuntimeError("BLAST is still running, press the button again later")
        time.sleep(8)
    js = requests.get(BLAST_URL, params={"CMD": "Get", "FORMAT_TYPE": "JSON2_S", "RID": rid}, headers=UA, timeout=120).json()
    search = js["BlastOutput2"][0]["report"]["results"]["search"]
    hit = search["hits"][0]
    d, h = hit["description"][0], hit["hsps"][0]
    lineage = ""
    try:
        x = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                         params={"db": "taxonomy", "id": d.get("taxid"), "retmode": "xml"}, headers=UA, timeout=30).text
        mm = re.search(r"<Lineage>(.*?)</Lineage>", x)
        lineage = mm.group(1) if mm else ""
    except Exception:
        pass
    return {"name": d.get("sciname") or d.get("title", "unknown"), "kingdom": norm_kingdom(lineage), "identity": h["identity"] / h["align_len"],
            "coverage": (h["query_to"] - h["query_from"] + 1) / search["query_len"], "accession": d.get("accession", ""),
            "evalue": h.get("evalue")}


@st.cache_data(show_spinner="Simulating organisms...")
def make_demo_organisms(n_species=500, seed=11):
    """SIMULATED practice data: marker sequences of n made-up species (6 kingdoms) + 6 unknown organisms, a reference list and a counts table."""
    rng = np.random.default_rng(seed)

    def mutate(s, rate, indel=0.0):
        out = []
        for ch in s:
            r = rng.random()
            if r < rate:
                out.append(rng.choice([b for b in "ACGT" if b != ch]))
            elif r < rate + indel / 2:
                continue
            elif r < rate + indel:
                out += [ch, rng.choice(list("ACGT"))]
            else:
                out.append(ch)
        return "".join(out)

    kings = ["Bacteria", "Fungi", "Archaea", "Plant", "Animal", "Protist"]
    epithets = ["alpha", "beta", "gamma", "delta"]
    root = "".join(rng.choice(list("ACGT"), 650))
    kbase = {k: mutate(root, 0.10) for k in kings}
    refs, queries = [], []
    for g in range(int(np.ceil(n_species / 4))):
        k = kings[g % len(kings)]
        gseq = mutate(kbase[k], 0.05)
        for ep in epithets:
            if len(refs) >= n_species:
                break
            sq = mutate(gseq, 0.015, 0.002)
            refs.append((f"Simgenus{g + 1:03d} {ep}", k, sq))
            queries.append(mutate(sq, 0.004, 0.001))
    queries.append(mutate(refs[0][2], 0.004, 0.001))                       # second variant of the first organism
    queries += [mutate(kbase[k], 0.10) for k in kings]                       # unknown organisms (not in the reference list)
    ids = [f"ASV{i + 1:03d}" for i in range(len(queries))]
    fa = "".join(f">{i}\n{q}\n" for i, q in zip(ids, queries))
    ref_fa = "".join(f">R{n + 1:03d} {nm} | {k}\n{q}\n" for n, (nm, k, q) in enumerate(refs))
    base = rng.dirichlet(np.ones(len(ids)) * 0.8)
    rank = np.argsort(-base)
    up, down = [int(rank[1]), int(rank[3])], [int(rank[2])]                 # strong, visible changes among common organisms
    rows, labs, smp = [], [], []
    for lab in ("control", "case"):
        for k in range(10):
            p = base * rng.lognormal(0, 0.25, len(ids))
            if lab == "case":
                p[up] *= 4
                p[down] *= 0.25
            rows.append(rng.multinomial(20000, p / p.sum()))
            labs.append(lab)
            smp.append(f"{lab}_{k + 1}")
    table = pd.DataFrame(rows, index=smp, columns=ids)
    table["label"] = labs
    return fa, ref_fa, table


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
DEFAULT_SPECIES = """Escherichia coli | Bacteria
Bacillus subtilis | Bacteria
Staphylococcus aureus | Bacteria
Pseudomonas aeruginosa | Bacteria
Mycobacterium tuberculosis | Bacteria
Methanocaldococcus jannaschii | Archaea
Halobacterium salinarum | Archaea
Saccharomyces cerevisiae | Fungi
Candida albicans | Fungi
Aspergillus fumigatus | Fungi
Homo sapiens | Animal
Drosophila melanogaster | Animal
Arabidopsis thaliana | Plant"""


def ncbi_ssu_records(species, kingdom, n=2):
    """Real small-subunit rRNA sequences from NCBI nucleotide: 16S for Bacteria/Archaea, 18S for eukaryotes.
    Returns [(accession, description, sequence), ...] (first = reference record, second = a different record of the same species)."""
    import time
    import requests
    if kingdom in ("Bacteria", "Archaea"):
        terms = [f'"{species}"[Organism] AND 16S ribosomal RNA[Title] AND 1300:1700[SLEN] AND srcdb_refseq[PROP]',
                 f'"{species}"[Organism] AND 16S ribosomal RNA[Title] AND 1300:1700[SLEN]']
    else:
        terms = [f'"{species}"[Organism] AND 18S ribosomal RNA[Title] AND 1500:2100[SLEN] AND srcdb_refseq[PROP]',
                 f'"{species}"[Organism] AND (18S ribosomal RNA[Title] OR small subunit ribosomal RNA[Title]) AND 1500:2100[SLEN]']
    ids = []
    for term in terms:
        r = requests.get(EUTILS + "esearch.fcgi", params={"db": "nuccore", "term": term, "retmax": 10, "retmode": "json",
                                                          "tool": "cancer-expression-explorer"}, headers=UA, timeout=30)
        r.raise_for_status()
        ids = r.json()["esearchresult"]["idlist"]
        time.sleep(0.4)                                   # NCBI allows ~3 requests per second without an API key
        if ids:
            break
    if not ids:
        return []
    f = requests.get(EUTILS + "efetch.fcgi", params={"db": "nuccore", "id": ",".join(ids[:n + 2]), "rettype": "fasta", "retmode": "text",
                                                     "tool": "cancer-expression-explorer"}, headers=UA, timeout=60)
    f.raise_for_status()
    time.sleep(0.4)
    recs = []
    for block in f.text.split(">")[1:]:
        lines = block.strip().split("\n")
        head, seq = lines[0], "".join(lines[1:])
        acc = head.split()[0]
        recs.append((acc, head[len(acc):].strip(), seq))
    return recs[:n]


def demo_counts(ids, seed=5):
    """SIMULATED read counts for the given sequence IDs (20 samples, 10 control + 10 case)."""
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(len(ids)) * 0.8)
    rank = np.argsort(-base)
    up, down = [int(rank[0]), int(rank[2])], [int(rank[1])]
    rows, labs, smp = [], [], []
    for lab in ("control", "case"):
        for k in range(10):
            p = base * rng.lognormal(0, 0.25, len(ids))
            if lab == "case":
                p[up] *= 4
                p[down] *= 0.25
            rows.append(rng.multinomial(20000, p / p.sum()))
            labs.append(lab)
            smp.append(f"{lab}_{k + 1}")
    table = pd.DataFrame(rows, index=smp, columns=ids)
    table["label"] = labs
    return table


REAL_EXAMPLE_B64 = (
    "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"
)


DEFAULT_GUT = """Bacteroides fragilis | Bacteria
Bacteroides thetaiotaomicron | Bacteria
Prevotella copri | Bacteria
Parabacteroides distasonis | Bacteria
Faecalibacterium prausnitzii | Bacteria
Akkermansia muciniphila | Bacteria
Escherichia coli | Bacteria
Bifidobacterium longum | Bacteria
Bifidobacterium adolescentis | Bacteria
Lactobacillus acidophilus | Bacteria
Enterococcus faecalis | Bacteria
Streptococcus salivarius | Bacteria
Veillonella parvula | Bacteria
Fusobacterium nucleatum | Bacteria
Clostridioides difficile | Bacteria
Roseburia intestinalis | Bacteria"""


def real_example_fasta():
    """Real data: the 200 most abundant forward-read sequences (16S V4 amplicon) of SRA run SRR42107822, read counts in the headers."""
    import base64
    import zlib
    return zlib.decompress(base64.b64decode("".join(REAL_EXAMPLE_B64))).decode()


def read_upload(f):
    """Text of an uploaded file; .gz files are unpacked."""
    import gzip
    raw = f.getvalue()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", "ignore")


def reads_to_asvs(text, top_n=200, min_count=5):
    """Raw amplicon reads (FASTA) -> the most abundant distinct sequences, like an ASV table of one sample.
    Paired files: the first record of each read ID is taken as forward read, the second (reverse) is ignored."""
    import collections
    import re
    cnt, seen, total, rid, seq = collections.Counter(), set(), 0, None, []

    def flush():
        nonlocal total
        if rid is None or rid in seen:
            return
        seen.add(rid)
        total += 1
        cnt[re.sub("[^ACGT]", "N", "".join(seq).upper().replace("U", "T"))] += 1

    for line in text.replace("\r", "").split("\n"):
        line = line.strip()
        if line.startswith(">"):
            flush()
            rid, seq = line[1:].split()[0] if line[1:].split() else str(len(seen)), []
        else:
            seq.append(line)
    flush()
    top = [(q, c) for q, c in cnt.most_common() if c >= min_count and "N" not in q and len(q) >= 30][:top_n]
    fa = "".join(f">ASV{i + 1:03d} size={c}\n{q}\n" for i, (q, c) in enumerate(top))
    return fa, {"reads": total, "unique": len(cnt), "kept": len(top), "covered": sum(c for _, c in top) / max(1, total)}


def msa_html(labels, colors, rows, start, end, width=100):
    import html
    pad = min(30, max(len(x) for x in labels))
    out = []
    for s0 in range(start, end, width):
        e0 = min(end, s0 + width)
        out.append(f"{'':<{pad + 3}}{s0 + 1}")
        for lab, col, r in zip(labels, colors, rows):
            seg, cells, k = r[s0:e0], [], 0
            while k < len(seg):
                j = k
                while j < len(seg) and seg[j] == seg[k]:
                    j += 1
                cells.append(f'<span style="background:{BASE_COL.get(seg[k], "#eee")};color:#000">{seg[k] * (j - k)}</span>')
                k = j
            out.append(f'<span style="color:{col};font-weight:700">■</span> {html.escape(lab[:pad].ljust(pad))} {"".join(cells)}')
        cons = "".join("*" if len({r[k] for r in rows}) == 1 and rows[0][k] != "-" else " " for k in range(s0, e0))
        out.append(f"{'':<{pad + 3}}{cons}&#8203;")
        out.append("&#8203;")
    return '<div style="overflow-x:auto"><pre style="font-size:12px;line-height:1.35">' + "\n".join(out) + "</pre></div>"


def organism_app():
    st.markdown("### 🌍 All organisms: identification, multiple alignment and abundance")
    st.sidebar.header("1. Sequences")
    src = st.sidebar.radio("Sequence source", ["Example (simulated)", "Real example: SRR42107822 (16S reads)", "Real data from NCBI", "Raw reads FASTA/.gz → ASVs", "Upload FASTA", "Paste FASTA"], key="org_src")
    table, ref_text, make_counts = None, "", False
    if src.startswith("Example"):
        n_sp = st.sidebar.slider("Number of simulated species", 12, 1000, 500, 4, key="org_nsp")
        fa_text, ref_text, table = make_demo_organisms(n_sp)
        st.caption("⚠️ **Simulated practice data**, not real organisms (made-up names, random sequences).")
        st.sidebar.download_button("Download example FASTA", fa_text, "example_organisms.fasta")
        st.sidebar.download_button("Download example reference FASTA", ref_text, "example_reference.fasta")
        st.sidebar.download_button("Download example abundance CSV", table.to_csv().encode(), "example_abundance.csv")
    elif src.startswith("Real example"):
        fa_text = real_example_fasta()
        st.caption("✅ **Real data:** the 200 most abundant sequences (16S V4 amplicon, ~250 bases) from SRA run **SRR42107822**. Read counts are in the FASTA headers, so abundance rate (%) is real. "
                   "This is one sample, so there is no case/control comparison. Names are not known yet: use BLAST or add NCBI references in the **Identification** tab.")
        st.sidebar.download_button("Download this FASTA", fa_text, "SRR42107822_top200.fasta")
    elif src.startswith("Raw reads"):
        rf_ = st.sidebar.file_uploader("Raw reads (FASTA or FASTA.gz)", type=["fa", "fasta", "fna", "txt", "gz"], key="org_raw")
        topn_ = st.sidebar.slider("Keep the most abundant sequences", 20, 1000, 200, 10, key="org_topn")
        minc_ = st.sidebar.slider("Minimum reads per sequence", 1, 50, 5, key="org_minc")
        if rf_ is None:
            st.info("Upload your raw amplicon reads (FASTA or FASTA.gz, for example from SRA). The app collapses identical reads into distinct sequences, keeps the most abundant ones and uses their read counts as abundance.")
            return
        with st.spinner("Collapsing reads into distinct sequences..."):
            fa_text, rstat = reads_to_asvs(read_upload(rf_), topn_, minc_)
        if not fa_text:
            st.error("No sequence passed the filters. Lower 'Minimum reads per sequence'.")
            return
        st.caption(f"✅ {rstat['reads']:,} reads (forward) → {rstat['unique']:,} distinct sequences → **{rstat['kept']} kept**, covering {rstat['covered'] * 100:.0f}% of the reads. "
                   "Rare sequences are mostly sequencing errors, so they are dropped.")
        st.sidebar.download_button("Download the kept sequences (FASTA)", fa_text, "asv_top.fasta")
    elif src.startswith("Real data"):
        spec_text = st.sidebar.text_area("Species (one per line: name | kingdom)", DEFAULT_SPECIES, height=240, key="org_species")
        make_counts = st.sidebar.checkbox("Add simulated read counts (demo only)", True, key="org_simcounts",
                                          help="Sequences and names are real. Read counts are made up, only so the abundance and prediction tabs have something to show.")
        if st.sidebar.button("⬇️ Download real sequences from NCBI", key="org_ncbi_btn"):
            lines = [x.strip() for x in spec_text.split("\n") if x.strip()][:40]
            bar = st.progress(0.0, text="Contacting NCBI...")
            refs_, qs_, found, failed = [], [], [], []
            for k, line in enumerate(lines):
                nm, _, kg = line.partition("|")
                nm, kg = nm.strip(), norm_kingdom(kg or "")
                bar.progress((k + 1) / len(lines), text=f"NCBI: {nm} ({k + 1}/{len(lines)})")
                if kg == "Unknown":
                    failed.append(f"{nm}: write a kingdom after | (Bacteria, Archaea, Fungi, Plant, Animal or Protist)")
                    continue
                try:
                    recs = ncbi_ssu_records(nm, kg)
                except Exception as e:
                    failed.append(f"{nm}: {e}")
                    continue
                if not recs:
                    failed.append(f"{nm}: no suitable rRNA record found")
                    continue
                refs_.append(f">{recs[0][0]} {nm} | {kg}\n{recs[0][2]}\n")
                q = recs[1] if len(recs) > 1 else recs[0]
                qs_.append(f">{q[0]}\n{q[2]}\n")
                found.append({"species": nm, "kingdom": kg, "reference record": recs[0][0], "query record": q[0],
                              "note": "" if len(recs) > 1 else "only one record found, query = reference"})
            bar.empty()
            st.session_state["org_ncbi"] = {"fa": "".join(qs_), "ref": "".join(refs_), "found": found, "failed": failed}
        data = st.session_state.get("org_ncbi")
        if not data or not data["fa"]:
            st.info("Edit the species list in the sidebar if you like, then press **Download real sequences from NCBI**. It takes about 1 second per species. "
                    "Small-subunit rRNA is used (16S for bacteria and archaea, 18S for eukaryotes).")
            if data and data["failed"]:
                st.warning("Nothing found. " + "; ".join(data["failed"][:5]))
            return
        fa_text, ref_text = data["fa"], data["ref"]
        st.caption("✅ **Real sequences downloaded from NCBI.** Reference = one rRNA record per species. Query = a *different* record of the same species, so the app has to identify it.")
        with st.expander(f"Downloaded records ({len(data['found'])} species)"):
            st.dataframe(pd.DataFrame(data["found"]), hide_index=True)
        if data["failed"]:
            st.warning("Not downloaded: " + "; ".join(data["failed"]))
    else:
        if src.startswith("Upload"):
            f = st.sidebar.file_uploader("Sequences (FASTA, any organisms)", type=["fa", "fasta", "fna", "txt", "gz"], key="org_fa")
            fa_text = read_upload(f) if f is not None else ""
        else:
            fa_text = st.sidebar.text_area("Paste FASTA here", height=150, key="org_paste")
        if not fa_text.strip():
            st.info("Give a FASTA file with marker-gene sequences (for example 16S for bacteria, ITS for fungi, COI for animals) in the sidebar. See the **Help** tab.")
            return
        rf = st.sidebar.file_uploader("Reference database FASTA (optional)", type=["fa", "fasta", "fna", "txt"], key="org_ref")
        ref_text = rf.getvalue().decode("utf-8", "ignore") if rf is not None else ""
        cf = st.sidebar.file_uploader("Abundance table CSV (optional: rows = samples, columns = sequence IDs + 'label')", type="csv", key="org_tab")
        table = pd.read_csv(cf, index_col=0) if cf is not None else None

    ids, descs, seqs, sizes = parse_fasta(fa_text)
    if len(ids) < 2:
        st.error("Need at least 2 DNA sequences of 30 bases or more.")
        return
    if make_counts:
        table = demo_counts(ids[:MAX_SEQS])
    if len(ids) > MAX_SEQS:
        st.warning(f"Only the first {MAX_SEQS} sequences are used (limit to keep the app responsive).")
        ids, descs, seqs, sizes = ids[:MAX_SEQS], descs[:MAX_SEQS], seqs[:MAX_SEQS], sizes[:MAX_SEQS]
    if any(len(s) > MAX_LEN for s in seqs):
        st.warning(f"Sequences longer than {MAX_LEN} bases are cut. Use marker genes, not whole genomes.")
        seqs = [s[:MAX_LEN] for s in seqs]

    st.sidebar.header("2. Settings")
    thr = st.sidebar.slider("Same organism group (OTU) if identity ≥ (%)", 80, 100, 97) / 100
    collapse = st.sidebar.checkbox("Add up sequences that are the same organism", value=True)
    padj_cut = st.sidebar.slider("Adjusted p-value below", 0.001, 0.1, 0.05, 0.001, key="org_padj")
    pp_cut = st.sidebar.slider("|abundance change| above (percentage points)", 0.0, 10.0, 1.0, 0.5, key="org_pp")

    # ---- alignment + identification
    rows = msa_center_star(tuple(ids), tuple(seqs))
    ident_m = msa_identity(rows)
    otu = cluster_otus(ident_m, thr)

    ref_text = ref_text + "\n" + st.session_state.get("org_extra_ref", "")
    r_ids, r_desc, r_seqs, _ = parse_fasta(ref_text) if ref_text.strip() else ([], [], [], [])
    r_names = [d.split("|")[0].strip() or i for i, d in zip(r_ids, r_desc)]
    r_kings = [norm_kingdom(d.split("|")[1] if "|" in d else d) for d in r_desc]
    ref_res = identify_against_refs(tuple(ids), tuple(seqs), tuple(r_names), tuple(r_kings), tuple(r_seqs)) if r_seqs else {}
    blast = st.session_state.get("org_blast", {})

    recs = []
    for k, sid in enumerate(ids):
        hit, method = None, ""
        if blast.get(sid) and "name" in blast[sid]:
            hit, method = blast[sid], "NCBI BLAST"
        elif ref_res.get(sid):
            hit, method = ref_res[sid], "Reference database"
        if hit:
            lvl = level_of(hit["identity"])
            taxon = hit["name"] if lvl == "species" else f"{hit['name'].split()[0]} sp." if lvl == "genus" else f"Unclassified ({otu[k]})"
            king = hit["kingdom"] if hit["identity"] >= 0.75 else "Unknown"
            recs.append({"id": sid, "length": len(seqs[k]), "closest match": hit["name"], "kingdom": king, "identity %": round(hit["identity"] * 100, 1),
                         "coverage %": round(hit["coverage"] * 100, 1), "level": lvl, "method": method, "taxon": taxon, "OTU": otu[k]})
        elif descs[k]:
            recs.append({"id": sid, "length": len(seqs[k]), "closest match": descs[k], "kingdom": norm_kingdom(descs[k]), "identity %": np.nan,
                         "coverage %": np.nan, "level": "name from FASTA header", "method": "FASTA header", "taxon": descs[k], "OTU": otu[k]})
        else:
            recs.append({"id": sid, "length": len(seqs[k]), "closest match": "", "kingdom": "Unknown", "identity %": np.nan, "coverage %": np.nan,
                         "level": "not identified", "method": "none", "taxon": otu[k], "OTU": otu[k]})
    ident = pd.DataFrame(recs)
    king_seq = dict(zip(ident["id"], ident["kingdom"]))
    tax_seq = dict(zip(ident["id"], ident["taxon"]))

    # ---- abundance table (samples x taxa)
    groups_ok, control, case = False, None, None
    if table is None:
        counts = pd.DataFrame([sizes], index=["all sequences"], columns=ids, dtype=float)
        lab_s = None
    else:
        if table.index.duplicated().any():
            st.warning("Sample names in the table are not unique, so numbers were added to make them unique.")
            table.index = [f"{n}_{k + 1}" for k, n in enumerate(table.index)]
        keep = [c for c in table.columns if c in ids]
        if not keep:
            st.error("No column of the abundance table matches a sequence ID of the FASTA file.")
            return
        if len(keep) < len([c for c in table.columns if c != "label"]):
            st.warning("Some table columns are not in the FASTA file and are ignored.")
        counts = table[keep].apply(pd.to_numeric, errors="coerce").fillna(0)
        lab_s = table["label"].astype(str) if "label" in table.columns else None
        if lab_s is not None and lab_s.nunique() >= 2:
            labs = sorted(lab_s.unique())
            control = st.sidebar.selectbox("Control group", labs, index=labs.index("control") if "control" in labs else 0, key="org_ctrl")
            copts = [x for x in labs if x != control]
            case = st.sidebar.selectbox("Case group", copts, index=copts.index("case") if "case" in copts else 0, key="org_case")
            groups_ok = True
    if collapse:
        counts_t = counts.T.groupby(pd.Series(tax_seq)[counts.columns].values).sum().T
        king_col = {t: king_seq[next(i for i in counts.columns if tax_seq[i] == t)] for t in counts_t.columns}
    else:
        counts_t = counts.copy()
        counts_t.columns = [f"{tax_seq[i]} [{i}]" for i in counts.columns]
        king_col = {f"{tax_seq[i]} [{i}]": king_seq[i] for i in counts.columns}
    counts_t = counts_t[counts_t.sum(axis=1) > 0]
    rel = counts_t.div(counts_t.sum(axis=1), axis=0) * 100          # abundance rate (%) per sample
    kcol = lambda t: KINGDOM_COL.get(king_col.get(t, "Unknown"), "#7f7f7f")

    tabs = st.tabs(["📊 Overview", "🔎 Identification", "🧬 Multiple alignment", "🌳 Phylogenetic tree", "📈 Abundance", "🤖 Prediction", "ℹ️ Help"])

    # ---- Overview
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sequences", len(ids))
        c2.metric("Organisms (taxa)", rel.shape[1])
        c3.metric("Kingdoms", int((ident["kingdom"] != "Unknown").groupby(ident["kingdom"]).any().sum()))
        c4.metric("Samples", rel.shape[0])
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("🔬 Species identified", ident.loc[ident["level"] == "species", "taxon"].nunique())
        d2.metric("Genera (genus level only)", ident.loc[ident["level"] == "genus", "taxon"].nunique())
        d3.metric("Unclassified groups", ident.loc[~ident["level"].isin(["species", "genus", "name from FASTA header"]), "taxon"].nunique())
        d4.metric("Named in FASTA header", ident.loc[ident["level"] == "name from FASTA header", "taxon"].nunique())
        st.caption("Species = identity ≥ 98.7% to a reference/BLAST match. Without a reference database or BLAST, species counts stay 0 and organisms are shown as OTU groups.")
        kmean = rel.mean().groupby(pd.Series(king_col)).sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        ax.bar(kmean.index, kmean.values, color=[KINGDOM_COL.get(k, "#7f7f7f") for k in kmean.index])
        ax.set_ylabel("abundance rate (%)")
        ax.set_title("Abundance rate by kingdom", fontsize=10)
        show_fig(fig)
        if lab_s is not None and groups_ok:
            sub_idx = [s for s in rel.index if lab_s[s] in (control, case)]
            Z = np.log2(rel.loc[sub_idx] + 0.01).to_numpy()
            Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-9)
            U, S, _ = np.linalg.svd(Z, full_matrices=False)
            pcs, expl = U[:, :2] * S[:2], (S ** 2) / np.sum(S ** 2) * 100
            fig, ax = plt.subplots(figsize=(4.6, 3.2))
            for g_, col in ((case, "firebrick"), (control, "steelblue")):
                m_ = np.array([lab_s[s] == g_ for s in sub_idx])
                ax.scatter(pcs[m_, 0], pcs[m_, 1], c=col, label=g_, s=30, alpha=0.85)
            ax.set_xlabel(f"PC1 ({expl[0]:.0f}%)")
            ax.set_ylabel(f"PC2 ({expl[1]:.0f}%)")
            ax.legend(fontsize=8)
            ax.set_title("Samples by organism abundance (PCA)", fontsize=10)
            show_fig(fig)

    # ---- Identification
    with tabs[1]:
        st.markdown("**Which organism is each sequence?** Closest match in your reference database, or in NCBI (BLAST), or the name written in the FASTA header.")
        if not r_seqs and not blast:
            st.info("No reference database loaded, so only the FASTA header names can be shown. Upload a reference FASTA (header: `>ID Genus species | Kingdom`) or use NCBI BLAST below.")

        def _color_king(v):
            return f"background-color:{KINGDOM_COL[v]};color:white;font-weight:600" if v in KINGDOM_COL else ""

        sty = ident.style if len(ident) <= 2000 else ident
        if len(ident) <= 2000:
            sty = (sty.map if hasattr(sty, "map") else sty.applymap)(_color_king, subset=["kingdom"])
        st.dataframe(sty, hide_index=True, height=min(420, 40 + 35 * len(ident)))
        st.caption("Level uses 16S rRNA rules of thumb: identity ≥ 98.7% species, ≥ 94.5% genus, ≥ 86.5% family. Other marker genes need other cut-offs. Kingdom is only trusted if identity ≥ 75%.")
        short = float(np.median([len(q) for q in seqs])) < 400
        if short:
            st.warning("Your sequences are short (< 400 bases, for example 16S V4). Genus is usually reliable, species often is **not**: treat species-level calls with care.")
        with st.expander("➕ Add real reference species from NCBI (to give names to your sequences)"):
            st.caption("Downloads one real 16S/18S rRNA record per species. Edit the list (name | kingdom). The default list is common human gut bacteria: change it to match your sample.")
            sp_text = st.text_area("Species", DEFAULT_GUT, height=200, key="org_refspecies")
            if st.button("⬇️ Download references from NCBI", key="org_refbtn"):
                lines_ = [x.strip() for x in sp_text.split("\n") if x.strip()][:60]
                bar_, out_, bad_ = st.progress(0.0, text="Contacting NCBI..."), "", []
                for k_, line_ in enumerate(lines_):
                    nm_, _, kg_ = line_.partition("|")
                    nm_, kg_ = nm_.strip(), norm_kingdom(kg_ or "Bacteria")
                    bar_.progress((k_ + 1) / len(lines_), text=f"NCBI: {nm_} ({k_ + 1}/{len(lines_)})")
                    try:
                        rr_ = ncbi_ssu_records(nm_, kg_, n=1)
                    except Exception as e:
                        bad_.append(f"{nm_}: {e}")
                        continue
                    if rr_:
                        out_ += f">{rr_[0][0]} {nm_} | {kg_}\n{rr_[0][2]}\n"
                    else:
                        bad_.append(f"{nm_}: no record")
                bar_.empty()
                st.session_state["org_extra_ref"] = out_
                st.session_state["org_extra_bad"] = bad_
                st.rerun()
            n_extra = st.session_state.get("org_extra_ref", "").count(">")
            if n_extra:
                st.success(f"{n_extra} real reference species loaded.")
            if st.session_state.get("org_extra_bad"):
                st.warning("Not found: " + "; ".join(st.session_state["org_extra_bad"][:8]))
        b1, b2, b3 = st.columns([2, 1, 2])
        db = b1.selectbox("NCBI database", ["core_nt", "16S_ribosomal_RNA", "ITS_RefSeq_Fungi"], index=1 if short else 0, key="org_db")
        nb_ = b2.number_input("How many (most abundant first)", 1, 10, min(5, len(ids)), key="org_nb")
        if b3.button("🔎 Identify with NCBI BLAST (internet, slow)", key="org_blast_btn"):
            todo = ids[:int(nb_)]
            bar, new = st.progress(0.0, text="Sending sequences to NCBI..."), dict(blast)
            rids = {}
            for sid in todo:
                try:
                    rids[sid] = blast_submit(seqs[ids.index(sid)], db)
                except Exception as e:
                    new[sid] = {"error": str(e)}
            for k, (sid, rid) in enumerate(rids.items()):
                bar.progress((k + 1) / max(1, len(rids)), text=f"Waiting for NCBI result {k + 1}/{len(rids)}...")
                try:
                    new[sid] = blast_result(rid) or {"error": "no hit found"}
                except Exception as e:
                    new[sid] = {"error": str(e)}
            st.session_state["org_blast"] = new
            st.rerun()
        errs = {k: v["error"] for k, v in blast.items() if v and "error" in v}
        if errs:
            st.warning("BLAST problems: " + "; ".join(f"{k}: {v}" for k, v in list(errs.items())[:5]))
        st.download_button("Download identification table (CSV)", ident.to_csv(index=False).encode(), "identification.csv")

    # ---- Multiple alignment
    with tabs[2]:
        labels = [f"{tax_seq[i]} [{i}]" for i in ids]
        cols = [KINGDOM_COL.get(king_seq[i], "#7f7f7f") for i in ids]
        L = len(rows[0])
        nvar = sum(1 for k in range(L) if len({r[k] for r in rows}) > 1)
        m1, m2, m3 = st.columns(3)
        m1.metric("Alignment length", L)
        m2.metric("Variable columns", nvar)
        m3.metric("Conserved (%)", f"{(1 - nvar / L) * 100:.1f}")
        win = min(600, L)
        start = st.slider("Show columns starting at", 0, max(0, L - win), 0, 50, key="org_start") if L > win else 0
        rwin = min(60, len(rows))
        r0 = st.slider("Show sequences starting at", 0, max(0, len(rows) - rwin), 0, 10, key="org_r0") if len(rows) > rwin else 0
        st.markdown(msa_html(labels[r0:r0 + rwin], cols[r0:r0 + rwin], rows[r0:r0 + rwin], start, min(L, start + win)), unsafe_allow_html=True)
        if len(rows) > rwin:
            st.caption(f"Showing sequences {r0 + 1}-{r0 + rwin} of {len(rows)} (the download has all of them).")
        st.caption("Colours: A green, C blue, G orange, T red, gap grey. Coloured square before each name = kingdom. * = same base in all sequences. Method: centre-star multiple alignment (free end gaps).")
        st.download_button("Download alignment (FASTA)", "".join(f">{n}\n{r}\n" for n, r in zip(ids, rows)), "alignment.fasta")
        with st.expander("Identity matrix (%)"):
            big = len(ids) > 60
            sz = min(9, max(4, 0.28 * len(ids) + 2))
            fig, ax = plt.subplots(figsize=(sz, sz * 0.9))
            stp = max(1, len(ids) // 800)                      # thin out very large matrices for plotting
            im = ax.imshow(ident_m[::stp, ::stp] * 100, cmap="viridis", vmin=50, vmax=100)
            if not big:
                ax.set_xticks(range(len(ids)))
                ax.set_yticks(range(len(ids)))
                ax.set_xticklabels(ids, rotation=90, fontsize=6)
                ax.set_yticklabels(ids, fontsize=6)
                for tl, c in zip(ax.get_xticklabels(), cols):
                    tl.set_color(c)
                for tl, c in zip(ax.get_yticklabels(), cols):
                    tl.set_color(c)
            else:
                ax.set_xlabel("sequences (names hidden when more than 60)")
            fig.colorbar(im, ax=ax, label="identity (%)", fraction=0.04)
            show_fig(fig)

    # ---- Phylogenetic tree
    with tabs[3]:
        if len(ids) < 3:
            st.info("A tree needs at least 3 sequences.")
        else:
            orient, scale = tree_controls("orgtree")
            TREE_MAX = 120
            reps, seen = [], set()
            for k, sid in enumerate(ids):                        # one representative per organism group
                if (tax_seq[sid], otu[k]) not in seen:
                    seen.add((tax_seq[sid], otu[k]))
                    reps.append(k)
            if len(reps) > TREE_MAX:
                reps = reps[:TREE_MAX]
            if len(reps) < 3:
                st.info("Fewer than 3 different organisms, so no tree.")
            else:
                if len(reps) < len(ids):
                    st.caption(f"Tree shows {len(reps)} representatives (one per organism group) of {len(ids)} sequences, so it stays readable.")
                names = [f"{tax_seq[ids[k]]} [{ids[k]}]" for k in reps]
                root = _neighbor_joining(names, 1 - ident_m[np.ix_(reps, reps)])
                _draw_tree(root, "Organisms: tree from the multiple alignment", "distance (1 - identity)", orient, scale,
                           leaf_colors={n: KINGDOM_COL.get(king_seq[ids[k]], "#7f7f7f") for n, k in zip(names, reps)},
                           legend={k_: KINGDOM_COL[k_] for k_ in KINGDOM_COL if k_ in {king_seq[ids[k]] for k in reps}})
            st.caption("Neighbor-joining tree. Label colour = kingdom. Short branches = very similar sequences.")

    # ---- Abundance
    with tabs[4]:
        st.markdown("**Abundance rate** = share of all reads that belong to an organism (%). This replaces log2 fold change in the human analysis.")
        top = rel.mean().sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(max(4.5, 0.45 * len(top) + 2), 3.2))
        ax.bar(range(len(top)), top.values, color=[kcol(t) for t in top.index])
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(top.index, rotation=60, ha="right", fontsize=8)
        for tl, t in zip(ax.get_xticklabels(), top.index):
            tl.set_color(kcol(t))
        ax.set_ylabel("mean abundance rate (%)")
        ax.set_title("Most abundant organisms (label colour = kingdom)", fontsize=10)
        show_fig(fig)
        if not groups_ok:
            st.info("Upload an abundance table with a 'label' column (two groups) to compare groups.")
            tb = pd.DataFrame({"kingdom": [king_col[t] for t in rel.columns], "abundance rate (%)": rel.mean().round(3).values}, index=rel.columns)
            st.dataframe(style_table(tb.sort_values("abundance rate (%)", ascending=False)))
        else:
            sub_idx = [s for s in rel.index if lab_s[s] in (control, case)]
            a, b = rel.loc[[s for s in sub_idx if lab_s[s] == case]], rel.loc[[s for s in sub_idx if lab_s[s] == control]]
            if min(len(a), len(b)) < 3:
                st.error("Each group needs at least 3 samples.")
            else:
                res = pd.DataFrame(index=rel.columns)
                res["kingdom"] = [king_col[t] for t in res.index]
                res[f"abundance rate {case} (%)"] = a.mean().round(3)
                res[f"abundance rate {control} (%)"] = b.mean().round(3)
                res["change (pp)"] = (a.mean() - b.mean())
                tt = stats.ttest_ind(a, b, equal_var=False)
                res["p_value"] = np.nan_to_num(tt.pvalue, nan=1.0)
                res["padj"] = multipletests(res["p_value"], method="fdr_bh")[1]
                res["DA"] = (res["padj"] < padj_cut) & (res["change (pp)"].abs() > pp_cut)
                res["direction"] = np.where(~res["DA"], "not significant", np.where(res["change (pp)"] > 0, "more abundant in " + case, "less abundant in " + case))
                c1, c2, c3 = st.columns(3)
                c1.metric("Differentially abundant", int(res["DA"].sum()))
                c2.metric(f"More in {case}", int((res["DA"] & (res["change (pp)"] > 0)).sum()))
                c3.metric(f"Less in {case}", int((res["DA"] & (res["change (pp)"] < 0)).sum()))
                vcol, tcol = st.columns([3, 2])
                with vcol:
                    nlp = -np.log10(res["padj"] + 1e-300)
                    fig, ax = plt.subplots(figsize=(6.2, 4.2))
                    ax.scatter(res["change (pp)"], nlp, c=np.where(~res["DA"], "lightgrey", np.where(res["change (pp)"] > 0, "firebrick", "steelblue")), s=60, alpha=0.85)
                    lab_set = res.index if len(res) <= 40 else res.sort_values("padj").index[:15]
                    for t in lab_set:
                        ax.annotate(t, (res.loc[t, "change (pp)"], nlp[t]), fontsize=8, xytext=(4, 4), textcoords="offset points", color=kcol(t), fontweight="bold")
                    ax.axvline(pp_cut, ls="--", c="black", lw=0.8)
                    ax.axvline(-pp_cut, ls="--", c="black", lw=0.8)
                    ax.axhline(-np.log10(padj_cut), ls="--", c="black", lw=0.8)
                    from matplotlib.lines import Line2D
                    ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=KINGDOM_COL[k], label=k) for k in KINGDOM_COL if k in set(king_col.values())], fontsize=7, loc="upper left")
                    ax.set_xlabel(f"abundance change, percentage points ({case} - {control})")
                    ax.set_ylabel("-log10(adjusted p-value)")
                    ax.set_title("Differential abundance (labels coloured by kingdom)", fontsize=10)
                    show_fig(fig)
                with tcol:
                    show = res.drop(columns=["DA"]).sort_values("padj")
                    show["change (pp)"] = show["change (pp)"].round(3)
                    show["p_value"] = [f"{x:.3g}" for x in show["p_value"]]
                    show["padj"] = [f"{x:.3g}" for x in show["padj"]]
                    st.dataframe(style_table(show), height=330)
                st.download_button("Download abundance table (CSV)", res.round(6).to_csv().encode(), "abundance_results.csv")
                # composition per sample
                tops = rel.loc[sub_idx].mean().nlargest(8).index
                comp = rel.loc[sub_idx, tops].copy()
                comp["Other"] = 100 - comp.sum(axis=1)
                order = [s for s in sub_idx if lab_s[s] == case] + [s for s in sub_idx if lab_s[s] == control]
                comp = comp.loc[order]
                fig, ax = plt.subplots(figsize=(7, 3.2))
                bottom, cmap = np.zeros(len(comp)), plt.get_cmap("tab10")
                for k, c in enumerate(comp.columns):
                    ax.bar(range(len(comp)), comp[c].values, bottom=bottom, color="lightgrey" if c == "Other" else cmap(k % 10), label=c, width=0.9)
                    bottom += comp[c].values
                ax.axvline(len([s for s in sub_idx if lab_s[s] == case]) - 0.5, color="black", lw=1)
                ax.set_xticks(range(len(comp)))
                ax.set_xticklabels(comp.index, rotation=90, fontsize=6)
                ax.set_ylabel("abundance rate (%)")
                ax.set_title(f"Composition per sample (left = {case}, right = {control})", fontsize=10)
                ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
                show_fig(fig)
                # heatmap
                da_top = res[res["DA"]].sort_values("padj").index[:25]
                if len(da_top) >= 2:
                    hm = np.log2(rel.loc[order, da_top] + 0.01).T
                    z = hm.sub(hm.mean(axis=1), axis=0).div(hm.std(axis=1) + 1e-9, axis=0)
                    fig, ax = plt.subplots(figsize=(7.5, 0.25 * len(da_top) + 1.6))
                    im = ax.imshow(z, cmap="RdBu_r", aspect="auto", vmin=-2, vmax=2)
                    ax.set_yticks(range(len(z.index)))
                    ax.set_yticklabels(z.index, fontsize=8)
                    for tl, t in zip(ax.get_yticklabels(), z.index):
                        tl.set_color(kcol(t))
                    ax.set_xticks([])
                    ax.axvline(len([s for s in sub_idx if lab_s[s] == case]) - 0.5, color="black", lw=1)
                    fig.colorbar(im, ax=ax, label="z-score", fraction=0.03)
                    ax.set_title("Heatmap of the most different organisms", fontsize=10)
                    show_fig(fig)

    # ---- Prediction
    with tabs[5]:
        st.success("**Algorithm:** Logistic Regression (scikit-learn) with StandardScaler on log2 abundance rate. Organisms are chosen by t-test + Benjamini-Hochberg on training samples only; checked on 20% unseen samples.")
        if not groups_ok:
            st.info("Prediction needs an abundance table with two groups (label column).")
        else:
            sub_idx = [s for s in rel.index if lab_s[s] in (control, case)]
            X, y = np.log2(rel.loc[sub_idx] + 0.01), pd.Series([int(lab_s[s] == case) for s in sub_idx], index=sub_idx)
            try:
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            except ValueError:
                st.warning("Not enough samples per group to split into training and test sets.")
                return
            a_, b_ = Xtr[ytr == 1], Xtr[ytr == 0]
            pv = np.nan_to_num(stats.ttest_ind(a_, b_).pvalue, nan=1.0)
            padj_ = pd.Series(multipletests(pv, method="fdr_bh")[1], index=Xtr.columns)
            sel = list(padj_[padj_ < padj_cut].sort_values().index[:50]) or list(padj_.nsmallest(3).index)
            mdl = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(Xtr[sel], ytr)
            pred, prob = mdl.predict(Xte[sel]), mdl.predict_proba(Xte[sel])[:, 1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Accuracy (test)", f"{accuracy_score(yte, pred):.2f}")
            c2.metric("ROC-AUC (test)", f"{roc_auc_score(yte, prob):.2f}" if yte.nunique() > 1 else "n/a")
            c3.metric("Test samples", len(yte))
            g1, g2 = st.columns(2)
            with g1:
                cm = confusion_matrix(yte, pred, labels=[0, 1])
                fig, ax = plt.subplots(figsize=(3.2, 2.7))
                ax.imshow(cm, cmap="Blues")
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
                ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
                ax.set_xticklabels([control, case]); ax.set_yticklabels([control, case])
                ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
                show_fig(fig)
            with g2:
                if yte.nunique() > 1:
                    fpr, tpr, _ = roc_curve(yte, prob)
                    fig, ax = plt.subplots(figsize=(3.2, 2.7))
                    ax.plot(fpr, tpr, color="firebrick", lw=2)
                    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
                    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curve")
                    show_fig(fig)
            st.caption("Organisms used: " + ", ".join(sel[:15]) + (" ..." if len(sel) > 15 else "") + ". Learning tool only. Not for medical use.")

    # ---- Help
    with tabs[6]:
        st.markdown(
            """
**Real example / raw reads:** *Real example: SRR42107822* is built into the app (top 200 sequences of that sequencing run). *Raw reads FASTA/.gz → ASVs* lets you upload any raw amplicon FASTA: identical reads are collapsed, the most abundant sequences are kept and their read counts become the abundance. Group comparison and prediction need several samples with an abundance table, so one run alone gives abundance rates only.

**Real data from NCBI:** choose this source, edit the species list (`Name | Kingdom`) and press the download button. The app fetches small-subunit rRNA (16S for bacteria/archaea, 18S for eukaryotes) from NCBI nucleotide: one record per species as the reference and a different record of the same species as the query. Read counts are optional and *simulated*. 16S and 18S are different genes, so distances between bacteria and eukaryotes are only rough.

**Sequences (FASTA):** marker genes of any organisms (16S for bacteria/archaea, ITS or 18S for fungi, COI for animals, rbcL/ITS for plants). Optional read count in the header: `>ASV1 size=250`.

**Reference database (optional FASTA):** `>R1 Escherichia coli | Bacteria`. The more complete it is, the better the identification. Without it use **NCBI BLAST** (internet) in the Identification tab.

**Abundance table (optional CSV):** rows = samples, columns = sequence IDs from the FASTA file, last column `label` (for example `control`, `case`).

| sample | ASV1 | ASV2 | ... | label |
|---|---|---|---|---|
| S1 | 120 | 30 | ... | control |

**What you get:** identification with kingdom colours, multiple sequence alignment (colour coded), phylogenetic tree, abundance rate (%) per organism instead of log2 fold change, differential abundance with volcano and heatmap, and a Logistic Regression prediction.

**Not covered here:** the human pathway tabs (p53, PI3K-AKT, MAPK, apoptosis ...) need human gene names, so they stay in the *Human cancer* mode. Whole-genome assembly or read mapping is not done here.
            """
        )


st.sidebar.header("0. What to analyse")
MODE = st.sidebar.radio("Mode", ["🧬 Human cancer (original)", "🌍 All organisms (identify + abundance)"], key="mode")
if MODE.startswith("🌍"):
    organism_app()
    st.stop()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("1. Data")
options = ["Example (simulated)"]
if os.path.exists(REAL_FILE):
    options.append("Breast cancer (GSE42568, real data)")
options.append("Upload my own")
source = st.sidebar.radio("Data source", options)

mutations = None
if source == "Upload my own":
    data_type = st.sidebar.radio("Values in the file are", ["Raw read counts (RNA-seq)", "Already log2 (microarray)"])
    counts_file = st.sidebar.file_uploader("Expression CSV (rows = samples, columns = genes + 'label')", type="csv")
    mut_file = st.sidebar.file_uploader("Mutations CSV (optional: sample, gene, mutation_type)", type="csv")
    if counts_file is None:
        st.info("Upload an expression CSV in the sidebar, or switch to another data source. See the **Help** tab for the format.")
        st.stop()
    data = pd.read_csv(counts_file, index_col=0)
    mutations = pd.read_csv(mut_file) if mut_file is not None else None
elif source.startswith("Breast"):
    data_type = "Already log2 (microarray)"
    data = pd.read_csv(REAL_FILE, index_col=0)
    _found = [f for f in sorted(glob.glob("*mutation*.csv")) if f != "simulated_mutations.csv"]
    if _found:
        mutations = pd.read_csv(_found[0])
else:
    data_type = "Raw read counts (RNA-seq)"
    data = pd.read_csv("simulated_counts.csv", index_col=0)
    mutations = pd.read_csv("simulated_mutations.csv")
    st.sidebar.caption("Simulated practice data, not real patients.")
    st.sidebar.download_button("Download example counts CSV", data.to_csv().encode(), "example_counts.csv")

is_log = data_type.startswith("Already")
MUT_SIMULATED = source.startswith("Example") or source.startswith("Breast")
if source.startswith("Example"):
    st.caption("⚠️ You are looking at **simulated practice data**, not real patients.")
elif source.startswith("Breast"):
    st.caption("✅ Real data: **GSE42568** (public GEO dataset), 104 breast cancer and 17 normal breast tissue samples.")

if "label" not in data.columns:
    st.error("The file needs a column named 'label'.")
    st.stop()

gene_cols = [c for c in data.columns if c != "label"]
data[gene_cols] = data[gene_cols].apply(pd.to_numeric, errors="coerce")
if data[gene_cols].isna().any().any():
    st.error("Gene columns must contain numbers only.")
    st.stop()

st.sidebar.header("2. Groups")
labels = sorted(data["label"].astype(str).unique())
if len(labels) < 2:
    st.error("The 'label' column needs at least two groups.")
    st.stop()
control = st.sidebar.selectbox("Control group", labels, index=labels.index("healthy") if "healthy" in labels else 0)
case_options = [l for l in labels if l != control]
case = st.sidebar.selectbox("Case group", case_options, index=case_options.index("cancer") if "cancer" in case_options else 0)

st.sidebar.header("3. Cut-offs")
padj_cut = st.sidebar.slider("Adjusted p-value below", 0.001, 0.1, 0.05, 0.001)
fc_cut = st.sidebar.slider("|log2 fold change| above", 0.5, 3.0, 1.0, 0.1)
default_apo = [g for g in gene_cols if g in PRO | ANTI]
apoptosis = st.sidebar.multiselect("Apoptosis genes", gene_cols, default=default_apo)

sub = data[data["label"].astype(str).isin([control, case])].copy()
sub["group"] = np.where(sub["label"].astype(str) == case, case, control)
n_case, n_control = int((sub["group"] == case).sum()), int((sub["group"] == control).sum())
if min(n_case, n_control) < 3:
    st.error("Each group needs at least 3 samples.")
    st.stop()

# ------------------------------------------------------------------ analysis
def to_log(df):
    return df.astype(float) if is_log else np.log2(df.astype(float) + 1)


log_counts = to_log(sub[gene_cols]).T          # rows = genes, columns = samples
case_cols = sub.index[sub["group"] == case]
ctrl_cols = sub.index[sub["group"] == control]


@st.cache_data
def run_deg(logc, case_idx, ctrl_idx, padj_cut, fc_cut):
    a, b = logc[list(case_idx)], logc[list(ctrl_idx)]
    res = pd.DataFrame(index=logc.index)
    res["log2FC"] = a.mean(axis=1) - b.mean(axis=1)
    tt = stats.ttest_ind(a, b, axis=1)
    res["t_stat"] = np.nan_to_num(tt.statistic, nan=0.0)
    res["p_value"] = np.nan_to_num(tt.pvalue, nan=1.0)
    res["padj"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["DEG"] = (res["padj"] < padj_cut) & (res["log2FC"].abs() > fc_cut)
    res["direction"] = np.where(~res["DEG"], "not significant", np.where(res["log2FC"] > 0, "up in " + case, "down in " + case))
    res["protein"] = [PROTEIN_INFO.get(g, "") for g in res.index]
    return res


result = run_deg(log_counts, tuple(case_cols), tuple(ctrl_cols), padj_cut, fc_cut)
n_deg = int(result["DEG"].sum())
n_up = int((result["DEG"] & (result["log2FC"] > 0)).sum())
n_down = int((result["DEG"] & (result["log2FC"] < 0)).sum())
top_deg = result[result["DEG"]].sort_values("padj").index.tolist()
present_apo = [g for g in apoptosis if g in result.index]


# ------------------------------------------------------------------ statistics helpers
def sig_stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def fmt_p(p):
    return "n/a" if p is None or pd.isna(p) else f"{p:.3g}"


def pathway_table(present, roles):
    """Per-gene table: log2FC, t-test p-value, stars, significant Yes/No, adjusted p, direction, role."""
    tb = result.loc[present, ["log2FC", "t_stat", "p_value", "padj", "direction"]].copy()
    tb["significance"] = [sig_stars(p) for p in tb["p_value"]]
    tb["significant"] = np.where(tb["p_value"] < 0.05, "Yes", "No")
    tb["role"] = list(roles)
    tb = tb.rename(columns={"t_stat": "t_test_t", "p_value": "t_test_p"})
    return tb[["log2FC", "t_test_t", "t_test_p", "significance", "significant", "padj", "direction", "role"]]


def table_view(tb):
    v = tb.copy()
    for c in ("log2FC", "t_test_t"):
        if c in v.columns:
            v[c] = v[c].round(3)
    for c in ("t_test_p", "padj"):
        if c in v.columns:
            v[c] = [f"{x:.3g}" for x in v[c]]
    return style_table(v)


def bar_with_stars(ax, labels, v_case, v_ctrl, stars, lab_case, lab_ctrl, ylabel, title, rot=0):
    x = np.arange(len(labels))
    ax.bar(x - 0.18, np.asarray(v_case, dtype=float), 0.36, label=lab_case, color="firebrick")
    ax.bar(x + 0.18, np.asarray(v_ctrl, dtype=float), 0.36, label=lab_ctrl, color="steelblue")
    tops = np.maximum(np.asarray(v_case, dtype=float), np.asarray(v_ctrl, dtype=float))
    ymax = float(np.nanmax(tops)) if len(tops) else 1.0
    ymax = ymax if ymax > 0 else 1.0
    h = ymax * 0.03
    for xi, top, st_ in zip(x, tops, stars):
        if st_ != "ns":
            y = top + h
            ax.plot([xi - 0.18, xi - 0.18, xi + 0.18, xi + 0.18], [y, y + h * 0.7, y + h * 0.7, y], color="black", lw=0.8)
            ax.text(xi, y + h * 0.5, st_, ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(top=ymax * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(title, fontsize=10)


STAR_NOTE = "Significance (t-test): * p < 0.05, ** p < 0.01, *** p < 0.001. The bracket + star compares the two bars of that gene (cancer vs healthy). No star = not significant."


def fisher_pathway(present):
    """2x2 table: genes up in case (passing the sidebar cut-offs) inside the pathway versus all other genes."""
    up = (result["DEG"] & (result["log2FC"] > 0)).to_numpy()
    inp = result.index.isin(present)
    a = int((up & inp).sum())
    b = int(inp.sum()) - a
    c = int((up & ~inp).sum())
    d = int((~inp).sum()) - c
    odds, p = stats.fisher_exact([[a, b], [c, d]])
    return a, b, c, d, odds, p


def fisher_mut(present):
    """Samples with at least one mutation in the pathway genes: case versus control (needs a mutation file)."""
    if mutations is None or not {"sample", "gene"}.issubset(mutations.columns):
        return None
    mm = mutations[mutations["gene"].astype(str).isin(present) & mutations["sample"].isin(sub.index)]
    carriers = set(mm["sample"])
    a = sum(s_ in carriers for s_ in case_cols)
    b = sum(s_ in carriers for s_ in ctrl_cols)
    _, p = stats.fisher_exact([[a, n_case - a], [b, n_control - b]])
    return a, b, p


def fisher_gene_table(present):
    """Per-gene Fisher test on counts: samples with HIGH expression (above that gene's median over all samples), case vs control."""
    expr = log_counts.loc[present]
    high = expr.gt(expr.median(axis=1), axis=0)
    rows = []
    for g in present:
        ca = int(high.loc[g, case_cols].sum())
        cb = int(high.loc[g, ctrl_cols].sum())
        odds, p = stats.fisher_exact([[ca, n_case - ca], [cb, n_control - cb]])
        rows.append({"gene": g, f"high_in_{case}": ca, f"high_in_{control}": cb, "odds_ratio": f"{odds:.3g}", "fisher_p": f"{p:.3g}",
                     "significance": sig_stars(p), "significant": "Yes" if p < 0.05 else "No"})
    return pd.DataFrame(rows).set_index("gene")


def pathway_stats(present, key, title):
    st.markdown(f"**Fisher test report ({title})**")
    st.dataframe(fisher_gene_table(present), height=260)
    st.caption(f"Per gene: 'high' = expression above that gene's median over all samples. Fisher's exact test compares how many {case} and {control} samples are high "
               f"(out of {n_case} and {n_control}). Same significance stars as the t-test.")
    a, b, c, d, odds, pf = fisher_pathway(present)
    st.caption(f"**Fisher test ({title}):** {a} of {len(present)} pathway genes are up in {case}, versus {c} of {c + d} other genes. "
               f"p = {fmt_p(pf)} ({'significant' if pf < 0.05 else 'not significant'}).")

    def _detail():
        st.markdown("**How Fisher's exact test was done here**")
        st.markdown(
            f"**Per gene (table):** for each gene, samples are called *high* (above the gene's median) or *low*. "
            f"The 2x2 table is {case}/{control} x high/low, and `scipy.stats.fisher_exact` gives the p-value, odds ratio and stars.\n\n"
            "**Whole pathway (below):**"
        )
        st.markdown(
            f"1. A gene is called **up** if it is up in {case} and passes both sidebar cut-offs (adjusted p and fold change).\n"
            f"2. Genes are split into two groups: inside this pathway and all other genes.\n"
            f"3. We count up / not-up genes in each group (2x2 table below).\n"
            f"4. `scipy.stats.fisher_exact` (two-sided) tests if the pathway has more (or fewer) up genes than expected by chance."
        )
        st.dataframe(pd.DataFrame({"up": [a, c], "not up": [b, d]}, index=["in pathway", "other genes"]))
        st.write(f"Odds ratio = {fmt_p(odds)}, Fisher p = {fmt_p(pf)} {sig_stars(pf)}")
        mf = fisher_mut(present)
        st.markdown("**Mutation counts (same test)**")
        if mf is None:
            st.caption("No mutation file loaded, so this part is skipped.")
        else:
            ma, mb, mp = mf
            st.dataframe(pd.DataFrame({"with mutation in pathway genes": [ma, mb], "without": [n_case - ma, n_control - mb]}, index=[case, control]))
            st.write(f"Fisher p = {fmt_p(mp)} {sig_stars(mp)}")
            if MUT_SIMULATED:
                st.caption("⚠️ Mutation data is simulated (practice).")
        st.caption("Fisher works on counts (up / not up, mutated / not mutated). Expression values use the t-test.")

    popup("📐 How Fisher was done", f"Fisher test: {title}", _detail, f"pop_fisher_{key}")


# ------------------------------------------------------------------ cancer pathway information
P53 = {"TP53": "promote", "CDKN1A": "promote", "BAX": "promote", "BBC3": "promote", "PMAIP1": "promote",
       "GADD45A": "promote", "ATM": "promote", "CHEK2": "promote", "MDM2": "inhibit"}
PI3K = {"EGFR": "promote", "ERBB2": "promote", "IGF1R": "promote", "PIK3CA": "promote", "PIK3CB": "promote",
        "AKT1": "promote", "AKT2": "promote", "MTOR": "promote", "RPS6KB1": "promote",
        "PTEN": "inhibit", "TSC1": "inhibit", "TSC2": "inhibit"}
MAPK = {"EGFR": "promote", "KRAS": "promote", "NRAS": "promote", "HRAS": "promote", "BRAF": "promote",
        "RAF1": "promote", "MAP2K1": "promote", "MAPK1": "promote", "MAPK3": "promote",
        "FOS": "promote", "JUN": "promote", "MYC": "promote", "DUSP1": "inhibit", "DUSP6": "inhibit", "NF1": "inhibit"}

COMMON_METHOD = (
    "**Method used in this app (same for every pathway):**\n"
    "- **t-test** (`scipy.stats.ttest_ind`) on log2 expression, case vs control, one gene at a time -> `p_value`.\n"
    "- **log2 fold change** = mean(case) - mean(control).\n"
    "- **Benjamini-Hochberg** correction for many genes -> `padj`.\n"
    "- **Fisher's exact test** for counts: up genes in the pathway vs other genes, and mutated vs not mutated samples."
)
COMMON_HOW = (
    "**How it was used:**\n"
    "1. Expression is turned to log2 values.\n"
    "2. Each pathway gene gets a t-test (cancer vs healthy). p < 0.05 = significant (Yes/No column, stars on the bars).\n"
    "3. The pathway gets one Fisher test on up genes (see the 📐 button).\n"
    "4. A simple verdict is written from the 'promote' and 'inhibit' genes that pass the sidebar cut-offs."
)
COMMON_MORE = (
    "- **GSEA / ORA** with a real database (KEGG, Reactome, MSigDB Hallmark), for example with `gseapy`.\n"
    "- **Pathway scores per patient** (ssGSEA, GSVA, PROGENy) instead of single genes.\n"
    "- **limma** for microarray data like GSE42568, or **DESeq2** for RNA-seq counts.\n"
    "- **Mann-Whitney test** if the data are not normal."
)

PATHWAYS = {
    "p53": {
        "genes": P53,
        "what": "p53 (gene TP53) is the guardian of the genome. After DNA damage it stops the cell cycle (through CDKN1A / p21) or starts apoptosis (BAX, BBC3, PMAIP1). MDM2 keeps p53 low in normal cells. TP53 is mutated in many cancers, so this pathway is often broken.",
        "read": "TP53, CDKN1A, BAX etc. are 'promote' (more = stronger p53 response). MDM2 is 'inhibit' because it switches p53 off.",
        "more": "A mutated p53 can still show normal RNA, so check TP53 mutations too. Use the Hallmark 'P53 pathway' gene set in GSEA. Protein level needs western blot or proteomics.",
        "up": "p53 response looks stronger", "down": "p53 response looks weaker",
    },
    "PI3K-AKT": {
        "genes": PI3K,
        "what": "Growth signals (EGFR, ERBB2) switch on PI3K, then AKT, then MTOR. This tells the cell to grow, survive and divide. PTEN is the brake. In cancer this pathway is often too active (PIK3CA mutations, PTEN loss).",
        "read": "EGFR, PIK3CA, AKT1, MTOR etc. are 'promote'. PTEN, TSC1, TSC2 are 'inhibit'.",
        "more": "This pathway works mostly by phosphorylation (phospho-AKT), which RNA cannot show, so proteomics would help. Check PIK3CA hotspot mutations. Hallmark set: 'PI3K AKT MTOR signaling'.",
        "up": "PI3K-AKT looks more active", "down": "PI3K-AKT looks less active",
    },
    "MAPK": {
        "genes": MAPK,
        "what": "A chain of signals RAS -> RAF -> MEK -> ERK that tells the nucleus to grow and divide. FOS, JUN and MYC switch on growth genes. DUSP genes and NF1 are brakes. KRAS or BRAF mutations keep the chain switched on.",
        "read": "KRAS, BRAF, MAPK1, FOS, JUN, MYC etc. are 'promote'. DUSP1, DUSP6, NF1 are 'inhibit'.",
        "more": "Check KRAS / BRAF mutations in the Mutations tab. A pathway activity score (for example PROGENy) can be better than single genes. Phospho-ERK needs protein data.",
        "up": "MAPK looks more active", "down": "MAPK looks less active",
    },
    "Apoptosis": {
        "genes": None,
        "what": "Apoptosis is programmed cell death. The outside route uses FAS, FADD and CASP8. The inside (mitochondria) route uses BAX, BAK1, CYCS, APAF1 and CASP9. CASP3, CASP6 and CASP7 finish the job. BCL2, BCL2L1, MCL1 and BIRC genes block it. Cancer cells often escape apoptosis.",
        "read": "Pro-apoptotic genes up, or anti-apoptotic genes down, means more apoptosis. The full bar chart is in the Apoptosis tab.",
        "more": "Compare the BAX / BCL2 ratio. Lab tests such as TUNEL or caspase assays show real cell death. Hallmark set: 'Apoptosis'.",
    },
    "Cell cycle": {
        "genes": CYCLE,
        "what": "The cell cycle goes G1 -> S -> G2 -> M. Cyclins and CDKs push it forward. RB1, p21 (CDKN1A) and p27 (CDKN1B) are brakes. Cancer cells often lose the brakes or push the accelerator too hard. The full bar chart is in the Cell cycle tab.",
        "read": "Cyclins, CDKs, E2F1, PLK1, AURKA/B are 'promote'. CDKN1A, CDKN1B, CDKN2A, RB1, TP53, ATM, CHEK2 are 'inhibit'.",
        "more": "Build a proliferation score from many genes (MKI67, TOP2A, MCM2...). CCND1 and RB1 matter for CDK4/6 inhibitor treatment in some breast cancers. Hallmark sets: 'G2M checkpoint', 'E2F targets'.",
    },
}


def pathway_gene_roles(name):
    if name == "Apoptosis":
        return {g: ("pro-apoptotic" if g in PRO else "anti-apoptotic" if g in ANTI else "unknown") for g in present_apo}
    return PATHWAYS[name]["genes"]


def stats_compare_table():
    sets = {"Apoptosis": list(present_apo), "Proliferation": list(PROLIF), "Cell cycle": list(CYCLE),
            "p53": list(P53), "PI3K-AKT": list(PI3K), "MAPK": list(MAPK)}
    rows = []
    for name, genes in sets.items():
        present = [g for g in genes if g in result.index]
        if not present:
            continue
        a, b, c, d, odds, pf = fisher_pathway(present)
        mf = fisher_mut(present)
        rows.append({
            "pathway": name, "genes in data": len(present),
            "t-test significant (p<0.05)": int((result.loc[present, "p_value"] < 0.05).sum()),
            "up genes (cut-offs)": a,
            "Fisher p (up genes)": f"{fmt_p(pf)} {sig_stars(pf)}",
            "Fisher p (mutations)": "n/a" if mf is None else f"{fmt_p(mf[2])} {sig_stars(mf[2])}",
        })
    return pd.DataFrame(rows).set_index("pathway") if rows else pd.DataFrame()

tabs = st.tabs(["📊 Overview", "🌋 DEGs", "🔥 Heatmap", "🤖 Prediction", "🧪 Mutations", "💀 Apoptosis", "🔁 Proliferation", "🔄 Cell cycle", "🛡️ p53", "📶 PI3K-AKT", "🔀 MAPK", "🧭 Cancer Pathways", "ℹ️ Help"])

# ---- Overview
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples", len(sub))
    c2.metric(case, n_case)
    c3.metric(control, n_control)
    c4.metric("Genes", len(gene_cols))
    if n_deg:
        st.info(f"**Key finding:** {n_deg} DEGs ({n_up} up and {n_down} down in {case}). Strongest: " + ", ".join(top_deg[:5]) + ".")
    else:
        st.info("No DEGs with the current cut-offs. Try relaxing them in the sidebar.")

    left, right = st.columns(2)
    with left:
        st.subheader("Samples in two dimensions (PCA)")
        mat = log_counts.T.to_numpy()
        top = np.argsort(mat.var(axis=0))[-500:]
        Z = mat[:, top]
        Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-9)
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        pcs = U[:, :2] * S[:2]
        expl = (S ** 2) / np.sum(S ** 2) * 100
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for grp, col in ((case, "firebrick"), (control, "steelblue")):
            m = (sub["group"] == grp).to_numpy()
            ax.scatter(pcs[m, 0], pcs[m, 1], c=col, label=grp, s=28, alpha=0.85)
        ax.set_xlabel(f"PC1 ({expl[0]:.0f}%)")
        ax.set_ylabel(f"PC2 ({expl[1]:.0f}%)")
        ax.legend(fontsize=8)
        ax.set_title("If the groups separate, expression differs", fontsize=10)
        show_fig(fig)
    with right:
        st.subheader("Expression per sample")
        if is_log:
            vals = log_counts.median(axis=0)
            ylab = "median log2 expression"
        else:
            vals = sub[gene_cols].sum(axis=1)
            ylab = "total read counts"
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.bar(range(len(vals)), vals.values, color=np.where(sub["group"] == case, "firebrick", "steelblue"), width=1.0)
        ax.set_xlabel(f"samples (red = {case}, blue = {control})")
        ax.set_ylabel(ylab)
        ax.set_xticks([])
        show_fig(fig)

    def _data_table():
        _tbl = sub[gene_cols[:40] + ["group"]].copy()
        st.dataframe(_tbl, height=420)
        if len(gene_cols) > 40:
            st.caption(f"Showing the first 40 of {len(gene_cols)} genes.")

    popup("📋 View data table", "Data table", _data_table, "pop_data")

    def _stats_compare():
        tbl = stats_compare_table()
        if tbl.empty:
            st.info("No pathway genes found in this data.")
            return
        st.dataframe(tbl)
        st.caption("t-test works on expression values (cancer vs healthy). Fisher's exact test works on counts: up genes in the pathway vs other genes, and samples with a mutation vs without. "
                   "Up = passes both sidebar cut-offs.")
        if MUT_SIMULATED and mutations is not None:
            st.caption("⚠️ Mutation counts come from simulated (practice) data.")

    popup("📐 Compare statistics (all pathways)", "Statistics of all pathways", _stats_compare, "pop_stats")

# ---- DEGs
with tabs[1]:
    c1, c2, c3 = st.columns(3)
    c1.metric("DEGs", n_deg)
    c2.metric(f"Up in {case}", n_up)
    c3.metric(f"Down in {case}", n_down)

    shown = ["log2FC", "p_value", "padj", "direction"] + (["protein"] if result["protein"].astype(bool).any() else [])
    vcol, tcol = st.columns([3, 2])
    with vcol:
        plot = result.copy()
        plot["nlp"] = -np.log10(plot["padj"] + 1e-300)
        colors = np.where(~plot["DEG"], "lightgrey", np.where(plot["log2FC"] > 0, "firebrick", "steelblue"))
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.scatter(plot["log2FC"], plot["nlp"], c=colors, s=14 if len(plot) > 100 else 60, alpha=0.8)
        label_set = set(top_deg[:15]) | set(present_apo if len(plot) <= 100 else [g for g in present_apo if g in top_deg])
        if len(plot) <= 100:
            label_set = set(plot.index)
        for g in label_set:
            ax.annotate(g + ("*" if g in apoptosis else ""), (plot.loc[g, "log2FC"], plot.loc[g, "nlp"]),
                        fontsize=8, xytext=(4, 4), textcoords="offset points", color=ann_color(g),
                        fontweight="bold" if (g in PRO or g in ANTI) else "normal")
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=c, label=l) for l, c in
                           (("pro-apoptotic", COL_PRO), ("anti-apoptotic", COL_ANTI), ("up", COL_UP), ("down", COL_DOWN), ("not significant", COL_NS))],
                  fontsize=7, loc="upper left", title="label colour", title_fontsize=7)
        ax.axvline(fc_cut, ls="--", c="black", lw=0.8)
        ax.axvline(-fc_cut, ls="--", c="black", lw=0.8)
        ax.axhline(-np.log10(padj_cut), ls="--", c="black", lw=0.8)
        ax.set_xlabel(f"log2 fold change ({case} vs {control})")
        ax.set_ylabel("-log10(adjusted p-value)")
        ax.set_title("Volcano plot (dots: red = up, blue = down; labels coloured by annotation; * = apoptosis gene)", fontsize=9)
        show_fig(fig)
    with tcol:
        t_up, t_down = st.tabs([f"⬆️ Up in {case}", f"⬇️ Down in {case}"])
        with t_up:
            st.dataframe(result[result["DEG"] & (result["log2FC"] > 0)].sort_values("padj").head(10)[shown].round(4).pipe(style_table), height=330)
        with t_down:
            st.dataframe(result[result["DEG"] & (result["log2FC"] < 0)].sort_values("padj").head(10)[shown].round(4).pipe(style_table), height=330)

    def _all_genes():
        st.dataframe(result.sort_values("padj")[shown + ["DEG"]].round(4), height=420)

    b1, b2 = st.columns(2)
    with b1:
        popup("📋 All genes table", "All genes", _all_genes, "pop_all")
    with b2:
        st.download_button("Download full DEG table (CSV)", result.round(6).to_csv().encode(), "deg_results.csv")

# ---- Heatmap
with tabs[2]:
    if n_deg < 2:
        st.info("Need at least 2 DEGs for a heatmap. Try relaxing the cut-offs in the sidebar.")
    else:
        top_n = min(30, n_deg)
        genes_h = result.loc[top_deg[:top_n]].sort_values("log2FC").index
        order = list(case_cols) + list(ctrl_cols)
        heat = log_counts.loc[genes_h, order]
        z = heat.sub(heat.mean(axis=1), axis=0).div(heat.std(axis=1) + 1e-9, axis=0)
        fig = plt.figure(figsize=(7.5, 0.22 * top_n + 2))
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 12 + top_n * 0.3], hspace=0.04)
        axb = fig.add_subplot(gs[0])
        axb.imshow(np.array([[1] * len(case_cols) + [0] * len(ctrl_cols)]), aspect="auto", cmap="coolwarm_r")
        axb.set_xticks([])
        axb.set_yticks([0])
        axb.set_yticklabels(["group"])
        ax = fig.add_subplot(gs[1])
        im = ax.imshow(z, cmap="RdBu_r", aspect="auto", vmin=-2, vmax=2)
        fig.colorbar(im, ax=ax, label="z-score (red = high, blue = low)", fraction=0.03)
        ax.set_yticks(range(len(z.index)))
        ax.set_yticklabels(z.index, fontsize=8)
        for _tl, _g in zip(ax.get_yticklabels(), z.index):
            _tl.set_color(ann_color(_g))
        ax.set_xticks([len(case_cols) / 2 - 0.5, len(case_cols) + len(ctrl_cols) / 2 - 0.5])
        ax.set_xticklabels([case, control])
        ax.axvline(len(case_cols) - 0.5, color="black", lw=1)
        axb.set_title(f"Top {top_n} DEGs by adjusted p-value (each column is a sample)")
        show_fig(fig)

# ---- Apoptosis
with tabs[5]:
    if not present_apo:
        st.info("No apoptosis genes found in this data. Choose genes in the sidebar.")
    else:
        mc = log_counts.loc[present_apo, case_cols].mean(axis=1)
        mk = log_counts.loc[present_apo, ctrl_cols].mean(axis=1)
        table = pathway_table(present_apo, ["pro-apoptotic" if g in PRO else "anti-apoptotic" if g in ANTI else "unknown" for g in present_apo])
        ca, cb = st.columns([3, 2])
        with ca:
            fig, ax = plt.subplots(figsize=(max(4.5, 0.4 * len(present_apo) + 2), 3.2))
            bar_with_stars(ax, present_apo, mc, mk, table["significance"].tolist(), case, control, "mean log2 expression", "Apoptosis genes",
                           rot=45 if len(present_apo) > 8 else 0)
            show_fig(fig)
        with cb:
            st.dataframe(table_view(table), height=300)
        st.caption(STAR_NOTE + " 'significant' = t-test p < 0.05.")
        sig = table[(table["padj"] < padj_cut) & (table["log2FC"].abs() > fc_cut)]
        anti_up = [g for g in sig.index if sig.loc[g, "role"] == "anti-apoptotic" and sig.loc[g, "log2FC"] > 0]
        pro_down = [g for g in sig.index if sig.loc[g, "role"] == "pro-apoptotic" and sig.loc[g, "log2FC"] < 0]
        pro_up = [g for g in sig.index if sig.loc[g, "role"] == "pro-apoptotic" and sig.loc[g, "log2FC"] > 0]
        anti_down = [g for g in sig.index if sig.loc[g, "role"] == "anti-apoptotic" and sig.loc[g, "log2FC"] < 0]
        if len(anti_up) + len(pro_down) > len(pro_up) + len(anti_down):
            st.success(f"Apoptosis looks **suppressed** in {case}: anti-apoptotic up ({', '.join(anti_up) or 'none'}), pro-apoptotic down ({', '.join(pro_down) or 'none'}).")
        elif len(pro_up) + len(anti_down) > 0 and len(pro_up) + len(anti_down) > len(anti_up) + len(pro_down):
            st.warning(f"Apoptosis genes look **increased** in {case}: pro-apoptotic up ({', '.join(pro_up) or 'none'}), anti-apoptotic down ({', '.join(anti_down) or 'none'}).")
        elif sig.empty:
            st.info("No apoptosis gene passes both cut-offs (adjusted p-value and fold change). Try relaxing them in the sidebar.")
        else:
            st.info("Mixed pattern: some apoptosis genes go up and some go down.")
        st.caption("This is an expression-based hint, not proof. The verdict only counts genes that pass both cut-offs in the sidebar.")
        pathway_stats(present_apo, "apo", "apoptosis")

        def _tree_popup():
            tg = st.selectbox("Gene", present_apo, key="tree_gene")
            species_tree_ui(tg, "poptree")

        popup("🌳 Phylogenetic tree", "Phylogenetic tree", _tree_popup, "pop_tree")
        st.markdown("---")
        gene_buttons(present_apo, "apo")

# ---- Mutations
with tabs[4]:
    if mutations is None:
        st.info("No mutation data loaded yet. Use one of these (sidebar, left): **(1)** upload your mutation CSV (columns: sample, gene, mutation_type), "
                "**(2)** put a file with 'mutation' in its name (for example gse42568_mutations_simulated.csv) in the GitHub repository next to app.py, "
                "or **(3)** tick 'Use auto-generated SIMULATED mutations' for practice data. Sample names must match the expression sample IDs (GSM...).")
    elif not {"sample", "gene"}.issubset(mutations.columns):
        st.error("Mutation file needs the columns 'sample' and 'gene'.")
    else:
        if MUT_SIMULATED:
            st.warning("⚠️ **Simulated (practice) mutation data.** GSE42568 has no real mutation data, so this tab only shows how the analysis works.")
        m = mutations[mutations["sample"].isin(sub.index)].copy()
        if m.empty:
            st.warning("None of the sample names in the mutation file match the expression samples. Sample names must be identical (for example the same GSM... IDs).")
        else:
            m["group"] = m["sample"].map(sub["group"])
            freq = m.groupby(["gene", "group"])["sample"].nunique().unstack(fill_value=0)
            for g in (case, control):
                if g not in freq.columns:
                    freq[g] = 0
            mt = pd.DataFrame({f"{case} %": (freq[case] / n_case * 100).round(1), f"{control} %": (freq[control] / n_control * 100).round(1)})
            mt_p = []
            for g in freq.index:
                ca_, cb_ = int(freq.loc[g, case]), int(freq.loc[g, control])
                mt_p.append(stats.fisher_exact([[ca_, n_case - ca_], [cb_, n_control - cb_]])[1])
            mt["fisher_p"] = [f"{p:.3g}" for p in mt_p]
            mt["significance"] = [sig_stars(p) for p in mt_p]
            mt["significant"] = ["Yes" if p < 0.05 else "No" for p in mt_p]
            st.subheader("Samples with a mutation, by gene (%)")
            mc1, mc2 = st.columns([3, 2])
            with mc1:
                if len(mt):
                    fig, ax = plt.subplots(figsize=(max(4.5, 0.4 * len(mt) + 2), 3.2))
                    bar_with_stars(ax, list(mt.index), mt[f"{case} %"], mt[f"{control} %"], mt["significance"].tolist(), case, control,
                                   "samples with a mutation (%)", "Mutations by gene", rot=45 if len(mt) > 8 else 0)
                    show_fig(fig)
            with mc2:
                st.dataframe(mt, height=260)
            st.caption("Fisher's exact test per gene on counts (mutated vs not mutated, case vs control). * p < 0.05, ** p < 0.01, *** p < 0.001.")

            def _mut_list():
                st.dataframe(m, height=420)

            popup("📋 Mutation list", "Mutation list", _mut_list, "pop_mut")
            st.caption("Mutations come from the mutation file. They cannot be found from expression values alone.")

def render_pathway(title, genes, key, text_up, text_down):
    present = [g for g in genes if g in result.index]
    if not present:
        st.info(f"None of the {title} genes are in this data.")
        return
    tb = pathway_table(present, [genes[g] for g in present])
    mc = log_counts.loc[present, case_cols].mean(axis=1)
    mk = log_counts.loc[present, ctrl_cols].mean(axis=1)
    pc, pt = st.columns([3, 2])
    with pc:
        fig, ax = plt.subplots(figsize=(max(4.5, 0.4 * len(present) + 2), 3.2))
        bar_with_stars(ax, present, mc, mk, tb["significance"].tolist(), case, control, "mean log2 expression", title, rot=45)
        show_fig(fig)
    with pt:
        st.dataframe(table_view(tb), height=300)
    st.caption(STAR_NOTE + " 'significant' = t-test p < 0.05; the verdict below uses the stricter sidebar cut-offs.")
    sg = tb[(tb["padj"] < padj_cut) & (tb["log2FC"].abs() > fc_cut)]
    on = [g for g in sg.index if (sg.loc[g, "role"] == "promote" and sg.loc[g, "log2FC"] > 0) or (sg.loc[g, "role"] == "inhibit" and sg.loc[g, "log2FC"] < 0)]
    off = [g for g in sg.index if (sg.loc[g, "role"] == "promote" and sg.loc[g, "log2FC"] < 0) or (sg.loc[g, "role"] == "inhibit" and sg.loc[g, "log2FC"] > 0)]
    if sg.empty:
        st.info(f"No {title} gene passes both cut-offs. Try relaxing them in the sidebar.")
    elif len(on) > len(off):
        st.success(f"{text_up} in {case}: " + ", ".join(on) + ".")
    elif len(off) > len(on):
        st.warning(f"{text_down} in {case}: " + ", ".join(off) + ".")
    else:
        st.info("Mixed pattern: some genes push the pathway up and some push it down.")
    st.caption("Expression-based hint only. 'promote' genes speed the pathway up, 'inhibit' genes slow it down.")
    pathway_stats(present, key, title)
    st.markdown("---")
    gene_buttons(present, key)


# ---- Proliferation
with tabs[6]:
    st.subheader("Cell proliferation genes")
    render_pathway("cell proliferation", PROLIF, "pro", "Proliferation looks more active", "Proliferation looks less active")

# ---- Cell cycle
with tabs[7]:
    st.subheader("Cell cycle pathway genes")
    render_pathway("cell cycle", CYCLE, "cyc", "Cell cycle looks more active (more division)", "Cell cycle looks less active")

# ---- p53 / PI3K-AKT / MAPK (own tabs)
for _ti, _name, _key, _genes in ((8, "p53", "p53", P53), (9, "PI3K-AKT", "pi3k", PI3K), (10, "MAPK", "mapk", MAPK)):
    with tabs[_ti]:
        st.subheader(f"{_name} pathway genes")
        st.caption(PATHWAYS[_name]["what"])
        render_pathway(f"{_name} pathway", _genes, _key, PATHWAYS[_name]["up"], PATHWAYS[_name]["down"])

# ---- Cancer Pathways (information for every pathway)
with tabs[11]:
    st.caption("Simplified gene lists written from general knowledge (like KEGG / Reactome maps, but not copied from them). Check a database before using them in a report. RNA shows gene activity, not protein activity.")
    _own = {"p53": "🛡️ p53", "PI3K-AKT": "📶 PI3K-AKT", "MAPK": "🔀 MAPK", "Apoptosis": "💀 Apoptosis", "Cell cycle": "🔄 Cell cycle"}
    pnames = list(PATHWAYS)
    for ptab, pname in zip(st.tabs(pnames), pnames):
        P = PATHWAYS[pname]
        roles = pathway_gene_roles(pname)
        with ptab:
            st.markdown(f"**What it is:** {P['what']}")
            missing = [g for g in roles if g not in result.index]
            st.markdown(("**Genes (role):** " + ", ".join(f"{g} ({r})" for g, r in roles.items())) if roles else "**Genes:** none selected")
            if missing:
                st.caption("Not in this data: " + ", ".join(missing))
            st.markdown(f"**How to read it:** {P['read']}")
            st.markdown(COMMON_METHOD)
            st.markdown(COMMON_HOW)
            st.markdown("**What else can be done:**\n" + COMMON_MORE)
            st.markdown(f"**Specific to this pathway:** {P['more']}")
            st.info(f"Bar chart, t-test table, significance and Fisher test for this pathway are in the **{_own[pname]}** tab.")

# ---- Help
with tabs[12]:
    st.markdown(
        """
**Expression CSV** (one row per sample):

| sample | TP53 | BAX | BCL2 | ... | label |
|---|---|---|---|---|---|
| C1 | 155 | 65 | 338 | ... | cancer |
| H1 | 192 | 139 | 131 | ... | healthy |

- First column: sample name. Other columns: gene values (numbers). Last column `label`: group of each sample (for example `healthy`, `benign`, `malignant`, `cancer`).
- Choose **Raw read counts** for RNA-seq counts, or **Already log2** for microarray data that is already log2 scaled.
- Pick the **control** and **case** groups in the sidebar. For malignant vs benign, set control = benign and case = malignant.

**Mutations CSV** (optional): columns `sample`, `gene`, `mutation_type`. For sequences and SNP checks also add `position` (coding-sequence position), `ref` and `alt` (single-base changes).

**Real breast cancer data:** GSE42568 (public, GEO) has 104 breast cancer and 17 normal breast tissue samples. It appears as a data source once the file `breast_cancer_gse42568.csv` is in the repository.

**Where the values come from:** Galaxy (featureCounts) or a GEO / TCGA table.

**Not covered:** alignment and read counting are done in Galaxy. Protein levels need proteomics data.
        """
    )

# ---- Prediction
with tabs[3]:
    st.markdown('<div style="font-size:22px;font-weight:700;margin-bottom:4px">🤖 Algorithm used: Logistic Regression</div>', unsafe_allow_html=True)
    st.success("**Algorithm:** Logistic Regression (scikit-learn) with StandardScaler.  \n"
               "**Genes chosen by:** t-test + Benjamini-Hochberg correction, on training samples only.  \n"
               "**Checked with:** accuracy, ROC-AUC, confusion matrix and ROC curve on unseen test samples.")
    with st.expander("Read the full algorithm, step by step", expanded=True):
        st.markdown(
            """
### How the prediction works
**1. Prepare data.** Expression is turned into log2 values. Samples are split into **80% training and 20% test** (stratified, so cancer and healthy appear in both parts; `random_state=42`).

**2. Choose genes (training samples only).** A t-test + Benjamini-Hochberg correction is run for every gene. Genes that pass both sidebar cut-offs (adjusted p-value and fold change) are kept: the best 50 by adjusted p-value. If no gene passes, the 3 best genes are used. Using only training samples avoids **data leakage**.

**3. Scale.** `StandardScaler` puts every selected gene on the same scale (mean 0, spread 1).

**4. Train Logistic Regression.** The model learns one weight (b) for each gene and turns the weighted sum into a probability between 0 and 1:
            """
        )
        st.latex(r"P(\text{case}) = \frac{1}{1 + e^{-(b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n)}}")
        st.markdown(
            """
Settings: `class_weight="balanced"` (the smaller group counts more, GSE42568 has 104 cancer vs 17 normal), `max_iter=1000`. scikit-learn defaults also apply: L2 regularisation (C = 1.0), lbfgs solver.

**5. Predict.** Probability >= 0.5 means the **case** group (for example cancer), otherwise the control group.

**6. Check.** The model is tested on the unseen 20%: **accuracy, ROC-AUC, confusion matrix, ROC curve**.

**7. New patients.** "Predict new patients" trains the same model again on all samples, with the same gene selection, and predicts the new sample.

### Why Logistic Regression
Simple, fast and easy to explain. It works well when there are many genes but few samples, and each gene's weight shows how much it pushes towards cancer or healthy.

### What else can be done
Random Forest, SVM, LASSO / Elastic Net logistic regression (selects genes inside the model), XGBoost, **k-fold cross-validation** (a more reliable score than one 80/20 split), and reporting sensitivity and specificity.
            """
        )
    X = to_log(sub[gene_cols])
    y = (sub["group"] == case).astype(int)
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    except ValueError:
        st.warning("Not enough samples per group to split into training and test sets.")
        st.stop()

    def select_genes(Xs, ys, max_genes=50):
        a, b = Xs[ys == 1], Xs[ys == 0]
        fc = a.mean() - b.mean()
        pv = np.nan_to_num(stats.ttest_ind(a, b).pvalue, nan=1.0)
        padj = pd.Series(multipletests(pv, method="fdr_bh")[1], index=Xs.columns)
        ok = padj[(padj < padj_cut) & (fc.abs() > fc_cut)].sort_values()
        sel = list(ok.index[:max_genes]) if len(ok) else list(padj.nsmallest(3).index)
        return sel

    def fit(Xs, ys):
        sel = select_genes(Xs, ys)
        mdl = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        mdl.fit(Xs[sel], ys)
        return mdl, sel

    model_tr, sel_tr = fit(Xtr, ytr)
    pred = model_tr.predict(Xte[sel_tr])
    prob = model_tr.predict_proba(Xte[sel_tr])[:, 1]
    st.subheader("Model check on unseen test samples")
    st.caption("Genes are chosen on training samples only (no data leakage). The model uses at most 50 genes.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy (test)", f"{accuracy_score(yte, pred):.2f}")
    c2.metric("ROC-AUC (test)", f"{roc_auc_score(yte, prob):.2f}" if yte.nunique() > 1 else "n/a")
    c3.metric("Test samples", len(yte))
    g1, g2 = st.columns(2)
    with g1:
        cm = confusion_matrix(yte, pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(3.2, 2.7))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([control, case])
        ax.set_yticklabels([control, case])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion matrix")
        show_fig(fig)
    with g2:
        if yte.nunique() > 1:
            fpr, tpr, _ = roc_curve(yte, prob)
            fig, ax = plt.subplots(figsize=(3.2, 2.7))
            ax.plot(fpr, tpr, color="firebrick", lw=2)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curve")
            show_fig(fig)
    st.caption("Genes used: " + ", ".join(sel_tr[:20]) + (" ..." if len(sel_tr) > 20 else "") + ". With few test samples these numbers can change a lot, and on simulated data they are very high.")

    st.subheader("Predict new patients")

    def _predict_new():
        final_model, sel_final = fit(X, y)
        mode = st.radio("Input", ["Pick a sample from the data", "Upload new patient CSV"], horizontal=True)
        if mode == "Pick a sample from the data":
            pick = st.selectbox("Sample", list(sub.index))
            new = sub.loc[[pick], gene_cols]
        else:
            up = st.file_uploader("New patient CSV (rows = patients, columns = genes, same type of values as the training data)", type="csv", key="newpat")
            if up is None:
                return
            new = pd.read_csv(up, index_col=0)
            missing = [g for g in sel_final if g not in new.columns]
            if missing:
                st.error("Missing gene columns: " + ", ".join(missing[:10]))
                return
        p_new = final_model.predict_proba(to_log(new[sel_final]))[:, 1]
        out = pd.DataFrame({"prediction": np.where(p_new >= 0.5, case, control), f"probability of {case}": p_new.round(3)}, index=new.index)
        st.dataframe(out)
        st.warning("Learning tool only. Not for medical use.")

    popup("🔮 Open patient predictor", "Predict new patients", _predict_new, "pop_pred")
    st.caption("Learning tool only. Not for medical use.")
