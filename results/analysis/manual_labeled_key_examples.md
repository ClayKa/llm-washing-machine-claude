# Manual Labeled Key Examples

First-pass labels for human review only.

## trend examples
- prime minister | PMI=12.531775 | diff=9.328769 | label=institutional_or_title | Very high PMI and very strong continuation gain for a title phrase.
- united states | PMI=10.262054 | diff=6.517823 | label=named_entity | Classic high-PMI geopolitical phrase with strong continuation gain.
- tropical storm | PMI=10.224356 | diff=6.333439 | label=lexicalized_phrase | Lexicalized weather phrase that scores high on both PMI and gain.
- civil war | PMI=9.279629 | diff=6.219364 | label=lexicalized_phrase | Canonical lexicalized historical phrase with strong continuation gain.
- carried out | PMI=8.558817 | diff=6.608598 | label=lexicalized_phrase | High-gain verbal collocation that behaves like a fixed phrase.
- tropical depression | PMI=10.741238 | diff=5.939016 | label=lexicalized_phrase | High-PMI meteorological phrase with strong positive gain.

## high-PMI low-priming counterexamples
- long tons | PMI=10.044392 | diff=-1.280511 | label=ambiguous_or_other | Very high PMI but negative continuation gain, making it a strong mismatch case.
- york times | PMI=8.581938 | diff=-0.186032 | label=ambiguous_or_other | Truncated-looking phrase with high PMI but almost no gain.
- final fantasy | PMI=10.548704 | diff=0.513987 | label=lexicalized_phrase | High-PMI named franchise phrase with surprisingly weak gain.
- studio album | PMI=8.723294 | diff=0.610986 | label=lexicalized_phrase | Phrase-like music term with high PMI but low gain.
- united kingdom | PMI=9.744602 | diff=3.328154 | label=named_entity | Named entity with high PMI but much weaker gain than similar country names.
- air force | PMI=9.332853 | diff=3.206699 | label=institutional_or_title | Institutional phrase with high PMI but only modest continuation gain.

## low/mid-PMI high-priming counterexamples
- they had | PMI=4.326199 | diff=4.231744 | label=syntactic_template | Low-to-mid PMI but high gain suggests a strong syntactic continuation effect.
- they have | PMI=4.129201 | diff=3.757605 | label=syntactic_template | Low-to-mid PMI with high gain, consistent with grammatical templating.
- have had | PMI=2.194447 | diff=3.735024 | label=syntactic_template | Low PMI but high gain from an auxiliary-template continuation.
- which they | PMI=3.289937 | diff=3.187785 | label=syntactic_template | Template-like relative-clause continuation with high gain.
- which she | PMI=3.216776 | diff=3.044458 | label=syntactic_template | Another syntactic-template continuation with strong gain despite low PMI.
- first time | PMI=5.157858 | diff=3.663296 | label=ambiguous_or_other | Moderate PMI and strong gain make it a useful mixed lexical/template case.

## multi-token representative cases
- los angeles | PMI=13.176512 | diff=14.237534 | label=named_entity | Multi-token head named entity with extremely strong sequence gain.
- san francisco | PMI=12.663622 | diff=14.587167 | label=named_entity | Multi-token head named entity and one of the strongest overall examples.
- new york | PMI=9.166023 | diff=2.693032 | label=named_entity | Multi-token place name with weaker gain than other city names.
- new zealand | PMI=9.363860 | diff=1.593200 | label=named_entity | Multi-token country name that is phrase-like but not maximally primed.
- north america | PMI=9.092933 | diff=4.220290 | label=named_entity | Multi-token region name with moderate-to-strong gain.
- tropical cyclone | PMI=10.881912 | diff=8.799607 | label=lexicalized_phrase | Multi-token lexicalized weather phrase with very strong gain.
