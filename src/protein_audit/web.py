"""Local-only browser interface for the protein audit engine."""

from __future__ import annotations

import html
import io
import json
import re
import zipfile
from pathlib import Path
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .analysis import analyze_records
from .models import AuditConfig, PanelConfig, SequenceRecord
from .provenance import build_manifest
from .reporting import build_bundle_contents, render_html
from .selection import select_panel
from .sequence import parse_fasta
from .validation import parse_objective, parse_outcomes_csv, validate_selection


DEFAULT_MAX_REQUEST_BYTES = 10 * 1024 * 1024


def _page(title: str, content: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · Protein Audit</title>
<style>
:root {{ --ink:#152522; --muted:#60706c; --paper:#f4f1e9; --card:#fffdf8; --line:#d7d6ce; --teal:#0f5c52; --mint:#d7ebe3; --amber:#efaa3c; --red:#a33b36; }}
* {{ box-sizing:border-box; }} body {{ margin:0; color:var(--ink); background:var(--paper); font-family:Inter,ui-sans-serif,system-ui,sans-serif; }}
header {{ padding:3rem max(1.2rem,6vw) 2.2rem; background:var(--ink); color:#f9f6ed; }}
.eyebrow {{ color:#9cc8bb; text-transform:uppercase; letter-spacing:.14em; font-size:.74rem; font-weight:750; }}
h1 {{ max-width:900px; margin:.6rem 0 .8rem; font:700 clamp(2.2rem,6vw,5rem)/.98 Georgia,serif; }}
header p {{ max-width:720px; color:#cad6d2; font-size:1.05rem; line-height:1.6; }}
main {{ width:min(1180px,calc(100% - 2rem)); margin:2rem auto 5rem; }}
.assurance {{ display:grid; grid-template-columns:repeat(3,1fr); gap:1px; background:var(--line); border:1px solid var(--line); margin-bottom:1.4rem; }}
.assurance div {{ background:var(--card); padding:1rem; }} .assurance strong {{ display:block; color:var(--teal); }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:1.4rem; align-items:start; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:clamp(1.1rem,3vw,2rem); box-shadow:0 14px 40px #253c3410; }}
h2 {{ margin:0 0 .4rem; font:700 1.65rem Georgia,serif; }} h3 {{ margin-top:1.6rem; }} .intro,.hint {{ color:var(--muted); line-height:1.55; }}
label {{ display:block; font-size:.85rem; font-weight:700; margin:1rem 0 .35rem; }}
input,textarea,select {{ width:100%; border:1px solid #bfc7c2; border-radius:9px; padding:.7rem .8rem; background:white; color:var(--ink); font:inherit; }}
input[type="checkbox"] {{ width:auto; margin-right:.45rem; }} .check {{ font-weight:600; color:var(--muted); }}
textarea {{ min-height:112px; resize:vertical; font-family:ui-monospace,monospace; font-size:.82rem; }}
input:focus,textarea:focus {{ outline:3px solid #77bca950; border-color:var(--teal); }}
.row {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.7rem; }}
.actions {{ display:flex; flex-wrap:wrap; gap:.65rem; margin-top:1.25rem; }}
button,.button {{ appearance:none; border:1px solid var(--teal); border-radius:999px; padding:.72rem 1rem; background:var(--teal); color:white; font-weight:750; cursor:pointer; text-decoration:none; }}
button.secondary {{ color:var(--teal); background:transparent; }}
.error {{ padding:1rem; margin-bottom:1rem; border-left:4px solid var(--red); background:#fff1ef; color:#6b211e; }}
table {{ width:100%; border-collapse:collapse; margin:1rem 0; }} th,td {{ padding:.65rem; text-align:left; border-bottom:1px solid var(--line); }} th {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }}
.number {{ font:700 1.7rem Georgia,serif; }} code {{ overflow-wrap:anywhere; }}
@media (max-width:800px) {{ .grid,.assurance,.row {{ grid-template-columns:1fr; }} header {{ padding-top:2rem; }} }}
</style>
</head>
<body>{content}</body></html>"""


def render_instructions() -> str:
    """The page a first-time user needs, including what the tool cannot do.

    Written for someone who did not build this. The limits sit on the same page
    as the instructions rather than in a separate caveats section, because a
    caveat a user has to go looking for is one they will not read before
    ordering a plate.
    """

    content = """
<header><div class="eyebrow">Instructions</div><h1>How to use this, and how far to trust it.</h1>
<p>Everything here runs on this machine. No sequence is uploaded, no remote model is
called, and the page loads no external assets. Stopping the server discards the
submitted data.</p></header>
<main>
<p class="intro"><a class="button" href="/">Back to the tool</a></p>

<section class="card">
<div class="eyebrow">Before you start</div>
<h2>Which tool to use</h2>
<p class="intro">This page handles panels up to a few thousand sequences, held in
memory. For a large library - tens of thousands of designs, or anything you would
call a screen - use the command line instead. It is disk-backed and writes a full
audit bundle:</p>
<pre><code>protein-audit screen candidates.fasta --output run --plate-size 96</code></pre>
<p class="hint">Same models, same selection logic, no memory ceiling.</p>
</section>

<section class="card">
<div class="eyebrow">01 &middot; Analyze</div>
<h2>Build a synthesis panel</h2>
<p class="intro"><strong>You supply</strong> a candidate FASTA, by file or paste. Everything
else is optional, and every optional input makes the answer better:</p>
<ul>
<li><strong>Reference FASTA</strong> - the parent or wild type. Without it, mutation-aware
evidence cannot be computed at all, and candidates are judged only on their own
properties.</li>
<li><strong>Reference structure</strong> (PDB or mmCIF) - enables the structure-aware prior:
burial, neighbour counts, contact shells. Set <em>Structure kind</em> to
<em>AlphaFold</em> for a predicted model so pLDDT is read correctly.</li>
<li><strong>Functional reference JSON</strong> or <strong>Function pack</strong> - declares the sites and
domains that must be preserved, so a candidate that breaks one is flagged rather
than quietly ranked.</li>
<li><strong>Fixed reference positions</strong> - residues that must not change, written
<code>42:D, 88:G</code>.</li>
</ul>
<p class="intro"><strong>You get back</strong> a ranked panel carrying, for every candidate, the
evidence behind its inclusion or exclusion: function calls with their sequence,
domain and site support, chemical-liability flags, a Protein-Sol solubility
score, and the gate each candidate passed or failed. <em>Download bundle</em> returns
the same run as a zip with machine-readable results, tables, a methods manifest
and citations.</p>
</section>

<section class="card">
<div class="eyebrow">02 &middot; Validate</div>
<h2>Compare with wet-lab outcomes</h2>
<p class="intro">Use this after a plate comes back. Supply the candidate FASTA and an
outcomes CSV with a <code>sequence_id</code> column matching the FASTA identifiers,
then declare what each numeric column means, one per line:</p>
<pre><code>activity:max
aggregation:min</code></pre>
<p class="intro">The result reports how the selection actually performed against those
outcomes. This is the only part of the tool that tells you whether the ranking
worked on <em>your</em> system rather than on a public benchmark, so it is worth doing
even when the answer is unflattering.</p>
</section>

<section class="card">
<div class="eyebrow">03 &middot; Benchmark</div>
<h2>Test function calls against known biology</h2>
<p class="intro">Supply labelled sequences and an integrity-checked Function Pack. You
get top-1 and top-5 performance, negative rejection, domain and site accuracy,
and confidence calibration. Use it to decide whether a Function Pack is fit for
the family you are working on, before trusting its calls.</p>
</section>

<section class="card">
<div class="eyebrow">Reading the result</div>
<h2>What these numbers do and do not support</h2>
<h3>The plate is a set, not a ranking</h3>
<p class="intro">Which wells get selected is the validated behaviour. The order
<em>within</em> the plate is not: measured across 38 held assays, no available ordering
beat the model score, and the model score itself barely beats a random shuffle
inside a plate it selected. <strong>Assay the whole plate.</strong> Do not work down it and
stop early.</p>
<h3>Enrichment, not prediction</h3>
<p class="intro">On held benchmarks the selection roughly doubles the hit rate: a
library that is 30% good yields a plate around 60% good. That is a triage signal,
not a prediction that any individual candidate will work.</p>
<h3>The models have a scope</h3>
<p class="intro">The heads predict solubility, expression, stability and general
mutational tolerance. They know nothing about catalysis, binding affinity,
selectivity, or any designed function. On a library built for a specific chemical
activity, treat the ranking as a filter that removes likely failures - not as a
ranking of likely successes.</p>
<h3>Findings are review flags</h3>
<p class="intro">Chemical-liability motifs depend on structural exposure, formulation,
pH, temperature, expression system and concentration, none of which are in an
amino-acid sequence. They are prompts to look, not defects.</p>
<h3>Nothing here is an experimental measurement</h3>
<p class="intro">The package does not claim to predict universal developability,
host-specific yield, manufacturability, immunogenicity, binding, activity or
experimental success.</p>
</section>

<section class="card">
<div class="eyebrow">Privacy</div>
<h2>What leaves this machine</h2>
<p class="intro">Nothing. The server binds to localhost only, makes no network calls,
loads no external fonts or scripts, and holds submitted data in memory for the
life of the process. There is no database and no telemetry. Before exposing this
interface beyond a workstation, put it behind an organisation-approved production
server: the built-in one is a development server and is not hardened for that.</p>
</section>

<p class="intro"><a class="button" href="/">Back to the tool</a></p>
</main>
"""
    return _page("Instructions", content)


def render_home(error: str | None = None, *, netsolp_enabled: bool = False) -> str:
    error_html = f'<div class="error" role="alert">{html.escape(error)}</div>' if error else ""
    config_fields = """
<div class="row">
  <div><label>Panel size<input name="panel_size" type="number" min="1" value="24"></label></div>
  <div><label>Identity threshold<input name="cluster_identity" type="number" min="0" max="1" step="0.01" value="0.90"></label></div>
  <div><label>Calculation pH<input name="ph" type="number" min="0" max="14" step="0.1" value="7.0"></label></div>
</div>
<div class="row">
  <div><label>Maximum high findings<input name="max_high_findings" type="number" min="0" placeholder="No limit"></label></div>
  <div><label>Maximum medium findings<input name="max_medium_findings" type="number" min="0" placeholder="No limit"></label></div>
  <div><label class="check"><input name="allow_ambiguous" type="checkbox">Allow B/J/O/U/X/Z</label></div>
</div>
<label>Fixed reference positions <span class="hint">(optional; e.g. 42:D, 88:G)</span><input name="fixed_positions" placeholder="42:D, 88:G"></label>
<label>Reference bundle <span class="hint">(optional; replaces the separate reference, functional JSON and PDB inputs below)</span><input type="file" name="reference_bundle_file" accept=".json,application/json"></label>
<label>Functional reference JSON <span class="hint">(optional; local schema 1.0 file)</span><input type="file" name="functional_annotations_file" accept=".json,application/json"></label>
<label>Function pack or targeted library <span class="hint">(optional; remains local)</span><input type="file" name="function_library_file" accept=".json,application/json"></label>
<label>Reference structure <span class="hint">(optional; local PDB or mmCIF file)</span><input type="file" name="structure_file" accept=".pdb,.ent,.cif,.mmcif,text/plain"></label>
<div class="row">
  <div><label>Structure kind<select name="structure_kind"><option value="auto">Auto</option><option value="experimental">Experimental</option><option value="alphafold">AlphaFold</option></select></label></div>
  <div><label>Structure chain<input name="structure_chain" placeholder="Best match"></label></div>
</div>
"""
    content = f"""
<header><div class="eyebrow">Private sequence intelligence</div><h1>Audit the campaign before you synthesize it.</h1>
<p>Sequence-based function hypotheses, Pfam-ready domain evidence, binding and catalytic-site checks, construct annotations and diversity-aware panel selection. Analysis runs entirely inside this package.</p></header>
<main>{error_html}
<div class="assurance"><div><strong>Local-only analysis</strong>Sequences stay on this machine.</div><div><strong>Evidence, not guesses</strong>Function calls show their sequence, domain and site support plus contradictions.</div><div><strong>Protein-Sol built in</strong>{'Protein-Sol plus the local NetSolP ensemble are enabled.' if netsolp_enabled else 'A real local score with no multi-gigabyte model download.'}</div></div>
<p class="intro">New here, or unsure what a result means? <a href="/instructions">Read the instructions</a> - what each section needs, what comes back, and what the numbers do and do not support.</p>
<div class="grid">
<section class="card"><div class="eyebrow">01 · Analyze</div><h2>Build a synthesis panel</h2><p class="intro">Paste FASTA or choose a local file. A reference sequence is optional. For very large unlabeled collections, use the package's disk-backed <code>screen</code> command.</p>
<form method="post" action="/analyze" enctype="multipart/form-data">
<label>Candidate FASTA file<input type="file" name="candidate_file" accept=".fa,.faa,.fasta,.txt"></label>
<label>Or paste candidate FASTA<textarea name="candidates" placeholder=">design_001&#10;MKT..."></textarea></label>
<label>Reference FASTA file <span class="hint">(optional)</span><input type="file" name="reference_file" accept=".fa,.faa,.fasta,.txt"></label>
<label>Or paste reference FASTA<textarea name="reference" placeholder=">parent&#10;MKT..."></textarea></label>
{config_fields}
<div class="actions"><button name="output" value="report">Run audit</button><button class="secondary" name="output" value="bundle">Download bundle</button></div>
</form></section>
<section class="card"><div class="eyebrow">02 · Validate</div><h2>Compare with wet-lab outcomes</h2><p class="intro">Outcome CSV must contain <code>sequence_id</code>. Declare each numeric outcome as maximize or minimize.</p>
<form method="post" action="/validate" enctype="multipart/form-data">
<label>Candidate FASTA file<input type="file" name="candidate_file" accept=".fa,.faa,.fasta,.txt"></label>
<label>Or paste candidate FASTA<textarea name="candidates"></textarea></label>
<label>Outcomes CSV file<input type="file" name="outcomes_file" accept=".csv,.txt"></label>
<label>Or paste outcomes CSV<textarea name="outcomes" placeholder="sequence_id,yield_mg_l&#10;design_001,84"></textarea></label>
<label>Objectives <span class="hint">(one per line; COLUMN:max or COLUMN:min)</span><textarea name="objectives" placeholder="yield_mg_l:max&#10;aggregation_percent:min"></textarea></label>
<label>Reference FASTA <span class="hint">(optional)</span><textarea name="reference"></textarea></label>
{config_fields}
<div class="actions"><button>Run validation</button></div>
</form></section>
<section class="card"><div class="eyebrow">03 · Benchmark</div><h2>Test function calls against known biology</h2><p class="intro">Supply labeled sequences and an integrity-checked Function Pack. The result reports top-1/top-5 performance, negative rejection, domains, sites and confidence calibration.</p>
<form method="post" action="/benchmark-function" enctype="multipart/form-data">
<label>Benchmark FASTA<input type="file" name="benchmark_candidate_file" accept=".fa,.faa,.fasta,.txt"></label>
<label>Or paste benchmark FASTA<textarea name="benchmark_candidates" placeholder=">known_001&#10;MKT..."></textarea></label>
<label>Expected labels CSV<input type="file" name="benchmark_expectations_file" accept=".csv,.txt"></label>
<label>Or paste expected labels<textarea name="benchmark_expectations" placeholder="sequence_id,expected_entry_id,expected_domains,expected_perturbed_sites"></textarea></label>
<label>Function Pack<input type="file" name="benchmark_function_pack_file" accept=".json,application/json" required></label>
<div class="actions"><button>Run function benchmark</button></div>
</form></section></div></main>"""
    content = content.replace('</main>', '<p><a href="/assisted">Assisted substitution scoring</a></p></main>')
    return _page("Local campaign audit", content)


def render_assisted_form(enabled: bool, error: str | None = None) -> str:
    message = f'<p role="alert">{html.escape(error)}</p>' if error else ''
    if not enabled:
        return _page('Assisted scoring', '<h1>Assisted scoring</h1><p>Start the server with '
                     '<code>--assisted-model-dir</code> pointing to the local v11 estimators.</p>')
    return _page('Assisted scoring', '''<main><h1>Assisted substitution scoring</h1>
<p>Upload a candidate cohort, its parent, a parent structure and a query-first A2M alignment.
Scores depend on the supplied cohort. This development model has no validated generalization guarantee for a new family.</p>'''
        + message + '''<form method="post" action="/assisted" enctype="multipart/form-data">
<p><label>Candidate FASTA <input type="file" name="assisted_candidates" required></label></p>
<p><label>Parent FASTA <input type="file" name="assisted_parent" required></label></p>
<p><label>Parent PDB or mmCIF <input type="file" name="assisted_structure" required></label></p>
<p><label>Query-first A2M alignment <input type="file" name="assisted_alignment" required></label></p>
<p><label>Alignment weights, optional <input type="file" name="assisted_weights"></label></p>
<p><label>Parent-verified ESM feature JSON <input type="file" name="assisted_esm_cache"></label></p>
<p>Supply the ESM cache, or configure local weights when starting the server with <code>--esm2-model-dir</code>.</p>
<p><label>Endpoint <select name="assisted_endpoint"><option value="activity">Activity</option>
<option value="binding">Binding</option><option value="expression">Expression</option>
<option value="stability">Stability</option><option value="organismal_fitness">Organismal fitness</option></select></label></p>
<button type="submit">Score cohort</button></form><p><a href="/">Core analysis</a></p></main>''')


def _form_text(fields: dict[str, str], file_key: str, text_key: str) -> str:
    return fields.get(file_key, "").strip() or fields.get(text_key, "").strip()


def _positive_int(raw: str, default: int) -> int:
    return int(raw.strip()) if raw.strip() else default


def _optional_int(raw: str) -> int | None:
    return int(raw.strip()) if raw.strip() else None


def _fixed_positions(raw: str) -> dict[int, str]:
    if not raw.strip():
        return {}
    result: dict[int, str] = {}
    for item in re.split(r"[,\s]+", raw.strip()):
        try:
            position_text, residue = item.split(":", maxsplit=1)
            position = int(position_text)
        except ValueError as exc:
            raise ValueError("fixed positions use POSITION:RESIDUE, for example 42:D") from exc
        residue = residue.upper()
        if position < 1 or len(residue) != 1:
            raise ValueError("fixed positions use a positive position and one-letter residue")
        if position in result:
            raise ValueError(f"fixed position {position} was specified more than once")
        result[position] = residue
    return result


def _analysis_from_fields(fields: dict[str, str]):
    candidate_text = _form_text(fields, "candidate_file", "candidates")
    if not candidate_text:
        raise ValueError("provide a candidate FASTA file or paste FASTA text")
    allow_ambiguous = fields.get("allow_ambiguous", "").lower() in {"1", "on", "true", "yes"}
    loaded_bundle = None
    bundle_text = fields.get("reference_bundle_file", "").strip()
    if bundle_text:
        if (
            _form_text(fields, "reference_file", "reference")
            or fields.get("functional_annotations_file", "").strip()
            or fields.get("structure_file", "").strip()
            or fields.get("structure_chain", "").strip()
        ):
            raise ValueError(
                "a reference bundle replaces the separate reference FASTA, functional JSON, structure and chain inputs"
            )
        from .reference_bundle import load_reference_bundle_text

        loaded_bundle = load_reference_bundle_text(bundle_text)
    audit_config = AuditConfig(
        ph=float(fields.get("ph", "7.0") or "7.0"),
        allow_ambiguous=allow_ambiguous,
        netsolp_model_path=fields.get("__netsolp_model_path") or None,
        pfam_hmm_path=fields.get("__pfam_hmm_path") or None,
        pfam_metadata_path=fields.get("__pfam_metadata_path") or None,
        hmmscan_path=fields.get("__hmmscan_path") or None,
        function_library_path=fields.get("__function_library_path") or None,
        function_library_data=fields.get("function_library_file") or None,
        functional_annotations_data=(
            loaded_bundle.functional_annotations_data
            if loaded_bundle else fields.get("functional_annotations_file") or None
        ),
        structure_data=(loaded_bundle.structure_data if loaded_bundle else fields.get("structure_file") or None),
        structure_kind=(
            loaded_bundle.structure_kind
            if loaded_bundle else fields.get("structure_kind", "auto") or "auto"
        ),
        structure_chain=(loaded_bundle.structure_chain if loaded_bundle else fields.get("structure_chain") or None),
    )
    records = parse_fasta(candidate_text, allow_ambiguous=allow_ambiguous)
    reference_text = _form_text(fields, "reference_file", "reference")
    reference: SequenceRecord | None = loaded_bundle.reference if loaded_bundle else None
    if reference_text and loaded_bundle is None:
        reference_records = parse_fasta(reference_text, allow_ambiguous=allow_ambiguous)
        if len(reference_records) != 1:
            raise ValueError("reference FASTA must contain exactly one record")
        reference = reference_records[0]
    results = analyze_records(records, config=audit_config, reference=reference)
    panel_config = PanelConfig(
        size=_positive_int(fields.get("panel_size", ""), 24),
        cluster_identity=float(fields.get("cluster_identity", "0.90") or "0.90"),
        maximum_high_findings=_optional_int(fields.get("max_high_findings", "")),
        maximum_medium_findings=_optional_int(fields.get("max_medium_findings", "")),
        fixed_positions=_fixed_positions(fields.get("fixed_positions", "")),
    )
    selection = select_panel(results, panel_config)
    return results, selection, audit_config, panel_config


def render_analysis(fields: dict[str, str]) -> str:
    results, selection, audit_config, panel_config = _analysis_from_fields(fields)
    manifest = build_manifest(results, audit_config, panel_config)
    return render_html(results, selection, manifest)


def build_bundle_zip(fields: dict[str, str]) -> bytes:
    results, selection, audit_config, panel_config = _analysis_from_fields(fields)
    contents = build_bundle_contents(
        results,
        audit_config=audit_config,
        panel_config=panel_config,
        selection=selection,
    )
    filenames = {
        "summary": "summary.csv",
        "results": "results.json",
        "metrics": "metrics.csv",
        "findings": "findings.csv",
        "annotations": "annotations.csv",
        "selection": "selection.json",
        "manifest": "manifest.json",
        "report": "report.html",
    }
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key, filename in filenames.items():
            archive.writestr(filename, contents[key].encode("utf-8"))
    return payload.getvalue()


def render_validation(fields: dict[str, str]) -> str:
    results, selection, _audit_config, _panel_config = _analysis_from_fields(fields)
    outcomes_text = _form_text(fields, "outcomes_file", "outcomes")
    if not outcomes_text:
        raise ValueError("provide an outcomes CSV file or paste CSV text")
    objective_tokens = [token for token in re.split(r"[,\s]+", fields.get("objectives", "").strip()) if token]
    parsed = [parse_objective(token) for token in objective_tokens]
    objectives = dict(parsed)
    if not objectives:
        raise ValueError("provide at least one objective such as yield_mg_l:max")
    if len(objectives) != len(parsed):
        raise ValueError("each objective column may be specified only once")
    validation = validate_selection(results, selection, parse_outcomes_csv(outcomes_text), objectives)
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(column)}</td><td>{html.escape(details['direction'])}</td>"
        f"<td>{details['observed_count']}</td>"
        f"<td>{_display(details['selected']['mean'])}</td>"
        f"<td>{_display(details['unselected']['mean'])}</td>"
        f"<td>{_display(details['difference_in_desired_direction'])}</td>"
        f"<td>{_display(details['selected_empirical_best_overlap_fraction'])}</td>"
        "</tr>"
        for column, details in validation["objectives"].items()
    )
    selected = ", ".join(selection.selected_ids) or "none"
    content = f"""
<header><div class="eyebrow">Retrospective validation</div><h1>Selection evidence, not a victory lap.</h1>
<p>Missing values are excluded. Positive direction-adjusted differences favor the selected panel, but do not prove prospective improvement.</p></header>
<main><p><a class="button" href="/">Run another campaign</a></p>
<section class="card"><div class="row"><div><div class="number">{validation['matched_sequence_count']}</div><div class="hint">matched designs</div></div>
<div><div class="number">{validation['sequence_coverage_fraction']:.1%}</div><div class="hint">outcome coverage</div></div>
<div><div class="number">{len(selection.selected_ids)}</div><div class="hint">selected designs</div></div></div>
<h3>Selected panel</h3><p>{html.escape(selected)}</p>
<h3>Outcome comparisons</h3><table><thead><tr><th>Outcome</th><th>Goal</th><th>N</th><th>Selected mean</th><th>Unselected mean</th><th>Desired-direction difference</th><th>Best-panel overlap</th></tr></thead><tbody>{rows}</tbody></table>
<details><summary>Machine-readable validation result</summary><pre>{html.escape(json.dumps(validation, indent=2, sort_keys=True))}</pre></details></section></main>"""
    return _page("Validation results", content)


def render_function_benchmark(fields: dict[str, str]) -> str:
    from .benchmark import benchmark_function_pack, benchmark_html, parse_function_expectations
    from .function_pack import load_function_pack

    fasta_text = _form_text(fields, "benchmark_candidate_file", "benchmark_candidates")
    expectations_text = _form_text(
        fields, "benchmark_expectations_file", "benchmark_expectations"
    )
    pack_text = fields.get("benchmark_function_pack_file", "").strip()
    if not fasta_text:
        raise ValueError("provide benchmark FASTA")
    if not expectations_text:
        raise ValueError("provide function benchmark expectations CSV")
    if not pack_text:
        raise ValueError("provide a Function Pack")
    result = benchmark_function_pack(
        parse_fasta(fasta_text),
        parse_function_expectations(expectations_text),
        load_function_pack(data=pack_text),
        pfam_hmm_path=fields.get("__pfam_hmm_path") or None,
        pfam_metadata_path=fields.get("__pfam_metadata_path") or None,
        hmmscan_path=fields.get("__hmmscan_path") or None,
    )
    return benchmark_html(result)


def _display(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return html.escape(str(value))


def _parse_request_fields(handler: BaseHTTPRequestHandler, max_request_bytes: int) -> dict[str, str]:
    try:
        content_length = int(handler.headers.get("Content-Length", "0"))
    except ValueError as exc:
        raise ValueError("invalid Content-Length") from exc
    if content_length <= 0:
        raise ValueError("empty request")
    if content_length > max_request_bytes:
        raise ValueError(f"request exceeds the {max_request_bytes // (1024 * 1024)} MB limit")
    body = handler.rfile.read(content_length)
    content_type = handler.headers.get("Content-Type", "")
    if content_type.startswith("application/x-www-form-urlencoded"):
        return {key: values[-1] for key, values in parse_qs(body.decode("utf-8")).items()}
    if not content_type.startswith("multipart/form-data"):
        raise ValueError("form must use multipart/form-data")
    envelope = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    message = BytesParser(policy=policy.default).parsebytes(envelope)
    fields: dict[str, str] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        try:
            fields[name] = payload.decode(part.get_content_charset() or "utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"field {name!r} is not UTF-8 text") from exc
    return fields


def make_handler(
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    netsolp_model_path: str | None = None,
    pfam_hmm_path: str | None = None,
    pfam_metadata_path: str | None = None,
    hmmscan_path: str | None = None,
    function_library_path: str | None = None,
    assisted_model_path: str | None = None,
    esm2_model_path: str | None = None,
):
    class ProteinAuditHandler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path == "/":
                self._send(
                    200,
                    render_home(netsolp_enabled=bool(netsolp_model_path)).encode("utf-8"),
                    "text/html; charset=utf-8",
                )
            elif path == "/instructions":
                self._send(
                    200, render_instructions().encode("utf-8"),
                    "text/html; charset=utf-8",
                )
            elif path == "/assisted":
                self._send(200, render_assisted_form(bool(assisted_model_path)).encode('utf-8'), 'text/html; charset=utf-8')
            elif path == "/health":
                self._send(200, b'{"status":"ok","external_network":false}', "application/json")
            else:
                self._send(404, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            try:
                fields = _parse_request_fields(self, max_request_bytes)
                if netsolp_model_path:
                    fields["__netsolp_model_path"] = netsolp_model_path
                if pfam_hmm_path:
                    fields["__pfam_hmm_path"] = pfam_hmm_path
                if pfam_metadata_path:
                    fields["__pfam_metadata_path"] = pfam_metadata_path
                if hmmscan_path:
                    fields["__hmmscan_path"] = hmmscan_path
                if function_library_path:
                    fields["__function_library_path"] = function_library_path
                if path == '/assisted':
                    if not assisted_model_path:
                        raise ValueError('The server has no configured Assisted estimators')
                    from .assisted import evaluate, render_result
                    cache_text = fields.get('assisted_esm_cache', '').strip()
                    cache = json.loads(cache_text) if cache_text else None
                    weight_text = fields.get('assisted_weights', '').strip()
                    weights = [float(x) for x in weight_text.split()] if weight_text else None
                    result = evaluate(fields.get('assisted_candidates', ''), fields.get('assisted_parent', ''),
                                      fields.get('assisted_structure', ''), fields.get('assisted_alignment', ''),
                                      Path(assisted_model_path), endpoint=fields.get('assisted_endpoint', 'activity'),
                                      esm_cache=cache, esm_model_dir=Path(esm2_model_path) if esm2_model_path else None,
                                      alignment_weights=weights)
                    self._send(200, render_result(result).encode('utf-8'), 'text/html; charset=utf-8')
                    return
                if path == "/analyze" and fields.get("output") == "bundle":
                    body = build_bundle_zip(fields)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", 'attachment; filename="protein-audit-bundle.zip"')
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/analyze":
                    page = render_analysis(fields)
                elif path == "/validate":
                    page = render_validation(fields)
                elif path == "/benchmark-function":
                    page = render_function_benchmark(fields)
                else:
                    self._send(404, b"Not found", "text/plain; charset=utf-8")
                    return
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            except (OSError, RuntimeError, ValueError, ImportError, KeyError) as exc:
                if path == '/assisted':
                    self._send(400, render_assisted_form(bool(assisted_model_path), str(exc)).encode('utf-8'), 'text/html; charset=utf-8')
                    return
                self._send(
                    400,
                    render_home(str(exc), netsolp_enabled=bool(netsolp_model_path)).encode("utf-8"),
                    "text/html; charset=utf-8",
                )

        def log_message(self, format: str, *args: object) -> None:
            # Avoid logging submitted sequence data. Standard logs contain only
            # method, path, status and response size.
            super().log_message(format, *args)

    return ProteinAuditHandler


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    *,
    netsolp_model_path: str | None = None,
    pfam_hmm_path: str | None = None,
    pfam_metadata_path: str | None = None,
    hmmscan_path: str | None = None,
    function_library_path: str | None = None,
    assisted_model_path: str | None = None,
    esm2_model_path: str | None = None,
) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("the built-in interface binds to localhost only")
    server = ThreadingHTTPServer(
        (host, port),
        make_handler(
            max_request_bytes,
            netsolp_model_path=netsolp_model_path,
            pfam_hmm_path=pfam_hmm_path,
            pfam_metadata_path=pfam_metadata_path,
            hmmscan_path=hmmscan_path,
            function_library_path=function_library_path,
            assisted_model_path=assisted_model_path,
            esm2_model_path=esm2_model_path,
        ),
    )
    print(f"Protein Audit is available locally at http://{host}:{server.server_port}")
    model_status = "NetSolP local inference enabled." if netsolp_model_path else "NetSolP is disabled."
    print(f"Press Ctrl+C to stop it. No external predictor services are used. {model_status}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
