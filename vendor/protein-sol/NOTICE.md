# Protein-Sol model notice

Protein Audit includes a Python port of the Protein-Sol sequence prediction
model released by the University of Manchester in October 2017.

Original implementation:

- Copyright (C) 2017 Jim Warwicker and Max Hebditch
- Licence: GNU General Public License, version 3 or later
- Source: https://protein-sol.manchester.ac.uk/software
- Official ZIP SHA-256: `4df32c61fca53adcb2394a528babd1ad85cb5c551bf7bd1c56d134097fb2b1b8`

Modifications in this distribution:

- ported the ten-feature model from Perl to native Python;
- retained the original intermediate feature rounding;
- isolated the score and feature contributions in a typed metric;
- added explicit applicability and non-standard-residue handling;
- added golden tests for both sequences and outputs bundled upstream.

The port is in `src/protein_audit/protein_sol.py`. Protein Audit 0.4.0 and later
is distributed under GPL-3.0-or-later. See the repository `COPYING` file.
