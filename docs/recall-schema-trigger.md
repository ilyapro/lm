# Recall schema triggers

Code: `retrieval.py` (`schema_trigger_by_name`, `_collect_schema_triggers`,
`_named_schemas_first`) and `score_gate.py` (`QueryRelevance`,
`trigger_gate_score`).

## Ordinary trigger discovery

With `LM_RECALL_SCHEMA_TRIGGER` unset or any value other than `name`, trigger
collection requires half of a saved trigger's terms, including for a short
instruction within a compound query. A trigger adds a candidate and can admit
it across scopes. The diagnostic `trigger_score` measures this overlap.
It can reach 1.0 even for a permutation.

Trigger matching and source lexical coverage share word splitting, equivalent
forms and stemming, retaining numbers, conditions and negation. Search
associations such as `timeout` and `latency` do not count as trigger overlap.
A category query can find a specific procedure through its content without
naming its trigger. Other shared terms still count toward partial overlap.
Matching terms alone cannot establish the polarity of a condition.

## Ordered titles and ranking

A title keeps all normalized words in sequence, including repeats, numbers,
negations, direction words and single-letter operands. Word splitting,
equivalent forms and stemming follow evidence normalization. For example,
`copy_a_to_b` matches `copy A to B`. Neither `copy B to A` nor `copy A from B`
names it. A query consisting entirely of search stop words cannot name a
procedure.

Ordinary recall uses the fraction of meaningful query terms matched by the
trigger as `trigger_coverage`. If all terms match, coverage requires the whole
ordered title. Otherwise a longer trigger, extra filler, a valid reordering
or a reversal could all claim full support. Failed confirmation gives zero
coverage. Partial query coverage still uses word overlap, so a clause of a
longer question can contribute even when other clauses use different wording.

Discovery retains a floor based on graph weight. Positive coverage lets
content similarity raise this floor. Schemas and procedural carriers citing
source records also get a contribution proportional to squared coverage.
When even the floor is zero, a schema found only by overlap stays available
behind scored results. Content, graph, scope, feedback and corrections
retain their ranking roles.

## Qualification

Main recall and the optional map share `QueryRelevance`. The channel scale
uses current query/source evidence with fixed weights. The separate trigger
scale divides trigger overlap by 0.95 and uses squared query coverage for
case-evidence carriers. Schema recipes retain short-instruction availability
with a coverage factor of 1. A result qualifies if either scale passes.

Both scales preserve low source confidence, superseded penalties and
query-relative/hub restrictions. Access, the net usefulness accumulator and
anchors affect discovery and ranking, not content qualification. A lookup
cannot qualify unchanged content by reinforcing those historical signals.
See the [shared qualification contract](recall-score-gate.md).

## Name mode

`LM_RECALL_SCHEMA_TRIGGER=name` is case-insensitive and disabled by default.
It changes no provider, model or threshold.

- Trigger overlap neither discovers nor scores candidates. Every node enters
  through BM25/vector/graph and uses the channel qualifier.
- Ranking uses the fixed `REFERENCE_WEIGHTS` rather than learned scope weights,
  and omits the positive correction prior. Historical ranking feedback and
  anchor discovery remain; sharing weights does not make ranking history
  qualification evidence. Corrections retain structural precedence.
- When the query matches a ranked schema's ordered title, the schema
  receives lexical support 1.0 and discovery BM25 1.0.
  If that evidence passes the channel qualifier or the main
  gate is off, matching schemas lead the base order in their ranked sequence.
  Present corrections then precede the nodes they supersede in the final
  ranking, including named schemas, before the gate and result limit apply.
- The name match is reported as `trigger_score=1.0` and `trigger` in diagnostic
  methods. This marker does not restore the separate trigger scale.
- After ranking, SQLite projects triggers only for ranked identities that are
  live schemas or concepts in the search scope. A repeatable selection can
  exclude other levels using the ranked nodes. A direct recall checks current
  levels at the trigger read, including changes committed since ranking.

## Limits

Title matching does not interpret punctuation, establish polarity or infer
which permutations preserve meaning. Rewordings can lose priority. Ordinary
partial overlap, lexical ties and semantic similarity can still surface a
reversed procedure, even first. Inspect the instruction before acting.

In both modes, a source that fails qualification can remain a bounded
`below_threshold` reference. Rank or a matching label alone does not establish
procedure authority or semantic applicability.
