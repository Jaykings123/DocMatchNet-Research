# DocMatchNet Research

DocMatchNet is an experimental provider-ranking project. The question I'm exploring is whether a model that adapts to the available preferences and constraints can rank candidates more reliably when some information is missing.

The notebooks compare conventional baselines, the original score-based DocMatchNet model, and a JEPA-style representation-learning approach. The evaluation focuses on top-ranked results and whether rankings remain stable when inputs are incomplete.

- [Experiment setup and notebook order](docmatchnet_jepa/README.md)
- [Experiment notebooks](docmatchnet_jepa/notebooks/)

This is ongoing research, not a clinical tool. I’m still checking that candidate ordering does not give away the expected ranking and that the models are compared on equivalent inputs. The saved notebook figures are exploratory, not publication-ready results.

Feedback is welcome, especially on baseline selection, split design, and tests for ranking shortcuts.
