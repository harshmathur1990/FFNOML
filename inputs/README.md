# Static inputs

Files every synthesis and inversion reads, kept here so that a checkout is complete. Run folders link to them
(`examples/inversion_run/README.md`); the tests read them from here unless `FFNO_ATOM_DIR` is set.

| File | Content |
| --- | --- |
| `atoms/atom.h6_tiago2.yaml` | 6-level H atom (Muspel YAML), converted from MULTI3D's `atom.h6_tiago2` with helita |
| `atoms/atom.h_fs_tiago2.yaml` | the H atom's n ≤ 5 levels split into their 25 fine-structure sublevels, 74 line components, on the 6-level atom's populations (`FFNOInversion.jl/scripts/build_hydrogen_fine_structure_atom.jl`) |
| `atoms/atom.ca2.yaml` | 5-level Ca II atom (Muspel YAML), converted from MULTI3D's `atom.ca2` with helita |
| `kurucz_6302.list` | Kurucz (K94) lines of the Fe I 6301.5 and 6302.5 Å region, synthesised in LTE |

The partition functions of the Wittmann EOS are `scripts/pf_Kurucz.input`, next to the Python EOS code that reads them.
