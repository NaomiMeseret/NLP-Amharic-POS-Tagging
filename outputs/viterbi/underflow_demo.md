# Underflow demonstration

- Quantity: Viterbi best-path joint probability P(W,T*) = pi(t1) * B(t1,w1) * product_i[A(t(i-1),ti) * B(ti,wi)]. This is not the observation marginal P(W).
- 
- Longest genuine test sentence
- Length: 74
- Raw best-path joint product: 6.5944834001539382e-224
- Finite log score: -513.89282737961162
- exp(log score): 6.5944834001530225e-224
- Independent sum of path logs: -513.89282737961139
- Underflow: False
- 
- Longest genuine WIC training sentence (authentic corpus sentence, not held-out test data)
- Length: 214
- Raw best-path joint product: 0
- Finite log score: -1571.7346452940822
- exp(log score): 0
- Independent sum of path logs: -1571.7346452940783
- Underflow: True
- The authentic training sentence demonstrates raw-product underflow. No available held-out test sentence underflows (the longest has 74 tokens), so the assignment's literal requirement for an underflowing test sentence remains unmet and needs instructor clarification.

```text
part	n	raw_product	exp(log_prob)	log_prob	log10_equivalent
Longest genuine test sentence	74	6.5944834001539382e-224	6.5944834001530225e-224	-513.89282737961162	-223.18081922062564
Longest genuine WIC training sentence (not test data)	214	0	0	-1571.7346452940822	-682.59568346738467
```
