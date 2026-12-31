# Third-party notices

Core scoring requires only the Python standard library. Optional features have separate dependencies.

Scientific publications and external resources used to define calculations and contextual findings are listed in each generated `manifest.json`. Citation does not imply that external authors endorse this package.

## Protein-Sol

Protein-Sol is included as a native Python model port. The original code is
Copyright (C) 2017 Jim Warwicker and Max Hebditch and is licensed under GNU GPL
version 3 or later. The port reproduces the two prediction examples bundled in
the official October 2017 archive. See `vendor/protein-sol/NOTICE.md` and
`COPYING`. The combined Protein Audit distribution is GPL-3.0-or-later.

## Optional assets

The optional NetSolP adapter can use NumPy and ONNX Runtime plus separately
installed NetSolP 1.0 ESM12 checkpoint files. No NetSolP code or model weights
are redistributed. The official NetSolP release states a BSD 3-Clause licence.

Pfam, UniProt, M-CSA, AlphaFold and PDB database assets are not redistributed.
The optional local adapters operate only on files supplied by the user. Users
must preserve the attribution and licence metadata applicable to those assets.

M-CSA enrichment records the source as M-CSA and its CC BY 4.0 licence in the
generated functional asset. Pfam metadata and HMM assets remain external,
user-supplied files and are cited in generated manifests when used.

The optional experimental database can be built from local UniProt exports
(CC BY 4.0), eSOL tables, a user-licensed BRENDA download (CC BY 4.0), local
SABIO-RK exports and individual ProteinGym assays (MIT project licence plus
original assay attribution). None of these external data archives is included
in the Python wheel. The locally built validation database remains outside the
wheel; consult the source data providers for redistribution requirements.

## Bundled miniprotein stability model

The compact model parameters were trained by this project from the stability task
distributed by TAPE, derived from Rocklin et al. (Science, 2017). The TAPE
repository is BSD-3-Clause and requires users of its datasets to describe and cite
every component. Protein Audit cites both TAPE and Rocklin in each model result.
No TAPE source code, raw sequences or raw measurements are included in the wheel;
the trained parameter file and reproducible training script are included. The
model remains experimental and has a strict applicability gate.

## Bundled empirical prescreen and mutation-stability models

The compact developability parameters were trained from Niwa/eSOL and Meltome
Atlas measurements distributed in the retained FLIP splits. The cross-species and
human thermal endpoints remain separate, and raw Meltome archives are not included
in the wheel. FLIP is AFL-3.0; the Meltome measurements should cite Jarzab et al.

The compact single-substitution parameters were trained from the official
FireProtDB 2.0 API export restricted to its curated ProTherm source. Linked parent
sequences were resolved from UniProt under CC BY 4.0 and mutation positions were
sequence-validated. The raw FireProtDB CSV and UniProt FASTA are not included in
the wheel. Every result cites Musil et al. (2026), DOI 10.1093/nar/gkaf1211.

## Bundled ProteinGym, NetSolP and RP3/SGC-derived parameters

The compact substitution-tolerance parameters were trained by this project from
the official ProteinGym v1.3 substitutions archive. ProteinGym project code and
data are distributed under the MIT licence; each underlying assay retains its
original citation requirements. No raw ProteinGym sequence or measurement table
is included in the wheel. Every model result cites the ProteinGym publication and
the retained validation record includes the exact source archive SHA-256.

The compact structure-aware substitution parameters additionally use ProteinGym's
official AlphaFold2 parent-structure archive as development data. No AlphaFold
coordinate file is included in the wheel. The bundled 364 KB fitted parameter file
was produced by this project; results cite ProteinGym plus the ProSST and S3F papers
that motivate residue-level sequence/structure integration.

The 0.23 combined mutation parameters additionally use the official ProteinGym
v1.3 A2M alignments and redundancy weights as development-only inputs. Neither the
alignment corpus nor the weights archive is distributed in the wheel. The bundled
file contains only fitted tree parameters and retains the same ProteinGym citation
and retrospective claim limits. MMseqs2, RSALOR and heavyweight protein-language
models are not copied, linked or redistributed by the offline package.

The compact soluble-expression and supplemental purification-usability parameters
were trained by this project from the official NetSolP 1.0 CSV datasets. No
NetSolP source code, ESM checkpoint, raw sequence table or upstream model weight is
included in the wheel. The official NetSolP release states a BSD 3-Clause licence;
results cite Thumuluri et al. The source CSV files remain development evidence
outside the distributable.

The separate SGC Stockholm small-scale production and SGC Toronto large-scale
purification parameters were trained from the public RP3 release. The RP3Net code
repository states an MIT licence. No RP3 source table, raw construct sequence or
upstream checkpoint is included in the wheel. The retained development record
hashes each source file, and generated results cite the RP3Net publication.

ThermoMPNN and other structure-mutation packages are not redistributed. The
optional adapter imports user-generated local results only and preserves their
model, version, unit, direction, sequence hashes and structure hash.

## Online companion services

The separate online companion can query official UniProt, AlphaFold DB, RCSB,
EMBL-EBI HMMER, InterProScan and SABIO-RK interfaces. No service database is
redistributed. Sequence submission is disabled by default and remains subject to
each provider's terms, fair-use limits and citation requirements.

Biohub ESMC/ESMFold2 support uses the optional Biohub `esm` SDK and API service.
The SDK/models state an MIT licence, but the hosted platform's current acceptable
use policy, access controls and account terms also apply. The SDK, model weights
and credentials are not included in Protein Audit distributions.
