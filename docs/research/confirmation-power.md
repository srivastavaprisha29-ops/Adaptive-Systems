# Prospective confirmation power
Computed locally using the corrected algorithm at 41c522ac99a82fd5c6568117669f298547ba3880. Three comparisons, familywise alpha .05, two exact binomial bounds per comparison, noninferiority margin .01. Values are marginal power percentages, not joint family power.

| n | wins .046 losses .028 | wins=losses=.01 | wins=losses=.037 | wins=losses=.075 |
|---:|---:|---:|---:|---:|
|528|13.18|2.41|0.44|0.29|
|2000|89.02|36.11|3.95|1.56|
|5000|100.00|93.31|21.96|7.14|
|10000|100.00|99.98|62.49|24.21|
|20000|100.00|100.00|96.78|64.70|
|40000|100.00|100.00|100.00|97.09|

Rounded values. Optimistic assumptions derive from development counts 23 wins and 14 losses in 500 images; not independent estimates. Do not choose sample size solely from this optimistic case. CIFAR-10.1 candidate of 2000 images may be underpowered. Historical reserve is already exposed and cannot be reused as independent confirmation. No final sample size or dataset approved. Do not relax the margin after seeing results. If independent data cannot support the original gate, report inconclusive noninferiority and distinguish exploratory compression findings from confirmatory speed claims. No promotion.
